"""
============================================================================
DEW C-UAV Analiz Aracı — Streamlit GUI
============================================================================
Kullanım:
    pip install streamlit numpy scipy matplotlib
    streamlit run dew_app.py
Açılan tarayıcı sekmesinden parametreleri interaktif olarak değiştirebilirsin.
============================================================================
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from dew_model import (LaserSource, Atmosphere, PointingSystem,
                       EngagementScenario, MATERIALS)

# ----------------------------------------------------------------------
# Sayfa konfigürasyonu
# ----------------------------------------------------------------------
st.set_page_config(page_title="DEW C-UAV Analizi", layout="wide",
                   initial_sidebar_state="expanded")

st.title("🎯 DEW Lazer-Hedef Etkileşim Modeli")
st.caption("Counter-UAV angaje envelope analizi — Strehl ayrıştırması, "
           "termal blooming, türbülans (sabit Cn² / HV5/7), hedef termal yanıt")

# ----------------------------------------------------------------------
# Sidebar — parametreler
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("🔦 Lazer")
    power_kw = st.slider("Güç (kW)", 0.5, 150.0, 10.0, 0.5)
    wavelength_label = st.selectbox("Dalga boyu",
                                    ["1.07 μm (fiber)",
                                     "1.55 μm (eye-safer)",
                                     "1.03 μm (Yb:YAG disk)",
                                     "2.10 μm (Tm:YAG)"])
    wavelength_map = {"1.07 μm (fiber)": 1.07e-6,
                      "1.55 μm (eye-safer)": 1.55e-6,
                      "1.03 μm (Yb:YAG disk)": 1.03e-6,
                      "2.10 μm (Tm:YAG)": 2.10e-6}
    wavelength = wavelength_map[wavelength_label]
    M2 = st.slider("M² ışın kalitesi", 1.0, 3.0, 1.3, 0.05)
    aperture_cm = st.slider("Açıklık çapı (cm)", 5.0, 60.0, 25.0, 1.0)

    st.header("🌫️ Atmosfer")
    turb_model = st.radio("Türbülans modeli", ["sabit Cn²", "HV 5/7"],
                          horizontal=True)
    if turb_model == "sabit Cn²":
        cn2_exp = st.slider("log₁₀(Cn²) [m⁻²ᐟ³]", -17.0, -12.0, -14.0, 0.25,
                            help="Zayıf 1e-16, orta 1e-14, kuvvetli 1e-13")
        cn2 = 10 ** cn2_exp
        h_shooter, h_target, hv_wind = 5.0, 100.0, 21.0
    else:
        h_shooter = st.slider("Atıcı irtifa (m AGL)", 0, 2000, 5, 5)
        h_target = st.slider("Hedef irtifa (m AGL)", 10, 5000, 200, 10)
        hv_wind = st.slider("HV üst-atmosfer rüzgar (m/s)", 5.0, 50.0, 21.0)
        cn2 = 1e-14

    col1, col2 = st.columns(2)
    with col1:
        ext_total_db = st.slider("Toplam extinction (dB/km)",
                                 0.05, 5.0, 1.3, 0.05)
    with col2:
        ext_abs_db = st.slider("Absorpsiyon (dB/km)",
                               0.01, 2.0, 0.22, 0.01)
    # dB/km -> 1/m: divide by 4343
    ext_total = ext_total_db / 4343
    ext_abs = ext_abs_db / 4343
    wind = st.slider("Yatay rüzgar hızı (m/s)", 0.5, 30.0, 4.0, 0.5)

    st.header("🎯 Pointing")
    jitter = st.slider("Track jitter (μrad RMS)", 0.5, 20.0, 3.0, 0.1)

    st.header("🛡️ Hedef Malzeme")
    material_label_map = {MATERIALS[k].name: k for k in MATERIALS}
    material_label = st.selectbox("Malzeme",
                                   list(material_label_map.keys()),
                                   index=1)
    material_key = material_label_map[material_label]
    target = MATERIALS[material_key]
    thickness_mm = st.slider("Kalınlık (mm)", 0.5, 10.0,
                              target.thickness * 1000, 0.1)
    # override thickness
    target = MATERIALS[material_key].__class__(
        **{**target.__dict__, "thickness": thickness_mm / 1000})

    st.header("⚙️ AO / Kalibrasyon")
    ao_turb = st.slider("AO turbulence lift", 0.0, 1.0, 0.5, 0.05,
                        help="0 = AO yok, 1 = ideal AO")
    ao_tb = st.slider("AO blooming lift", 0.0, 1.0, 0.2, 0.05)
    n_c = st.slider("Blooming kritik N", 100.0, 2000.0, 500.0, 50.0,
                    help="S_TB = 0.5 olduğu N_D değeri")

# ----------------------------------------------------------------------
# Nesneleri kur
# ----------------------------------------------------------------------
laser = LaserSource(power=power_kw * 1000, wavelength=wavelength,
                    M2=M2, aperture_diameter=aperture_cm / 100,
                    name=wavelength_label)

if turb_model == "sabit Cn²":
    atm = Atmosphere(extinction_total=ext_total, extinction_absorption=ext_abs,
                     wind_speed=wind, turbulence_model="constant",
                     cn2_constant=cn2)
else:
    atm = Atmosphere(extinction_total=ext_total, extinction_absorption=ext_abs,
                     wind_speed=wind, turbulence_model="hv57",
                     altitude_shooter=h_shooter, altitude_target=h_target,
                     hv_wind=hv_wind)

ptg = PointingSystem(jitter_rms=jitter * 1e-6)
scenario = EngagementScenario(laser, atm, ptg, target,
                              blooming_critical_N=n_c,
                              ao_compensation_turbulence=ao_turb,
                              ao_compensation_blooming=ao_tb)

# ----------------------------------------------------------------------
# Tab'lar
# ----------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["🎯 Tek Angaje", "📈 Mesafe Süpürme", "🔥 Trade Space", "🌫️ Türbülans Karşılaştırma"])

# =====================================================================
# TAB 1 — Tek angaje değerlendirmesi
# =====================================================================
with tab1:
    range_m = st.slider("Angaje mesafesi (m)", 100, 5000, 1500, 25,
                        key="range_single")
    res = scenario.evaluate(range_m)

    # KPI kartları
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("⏱️ Time-to-Defeat",
              f"{res.TTD:.2f} s" if res.TTD < 1e4 else "∞",
              delta=f"rejim: {res.thermal['regime']}")
    c2.metric("☀️ Peak Intensity",
              f"{res.peak_intensity_W_per_cm2:.0f} W/cm²")
    c3.metric("🌟 Total Strehl",
              f"{res.propagation.strehl_total:.4f}")
    c4.metric("📡 Transmission",
              f"{res.propagation.transmission*100:.1f} %")

    st.markdown("### Strehl Ayrıştırma")
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("S_turbulence", f"{res.propagation.strehl_turbulence:.3f}")
    sc2.metric("S_jitter",      f"{res.propagation.strehl_jitter:.3f}")
    sc3.metric("S_thermal_blooming",
               f"{res.propagation.strehl_thermal_blooming:.3f}")

    st.markdown("### Atmosferik Parametreler")
    ac1, ac2, ac3, ac4 = st.columns(4)
    ac1.metric("Fried r₀ (cm)", f"{res.propagation.fried_r0*100:.1f}")
    ac2.metric("D / r₀", f"{res.propagation.D_over_r0:.2f}")
    ac3.metric("Rytov σ²_R", f"{res.propagation.rytov_variance:.3f}")
    ac4.metric("Distortion N_D", f"{res.propagation.distortion_number:.1f}")

    st.markdown("### Spot Boyutu @ Hedef")
    gc1, gc2, gc3 = st.columns(3)
    gc1.metric("Diff-limited radius (cm)",
               f"{res.propagation.w_diff*100:.2f}")
    gc2.metric("Long-term radius (cm)",
               f"{res.propagation.w_LT*100:.2f}")
    gc3.metric("Absorbed flux (W/cm²)",
               f"{res.thermal['absorbed_flux']/1e4:.1f}")

    with st.expander("📋 Detaylı çıktı"):
        st.code(res.summary())

    # Görsel: Strehl pasta grafiği
    fig_pie, ax_pie = plt.subplots(figsize=(8, 3.5))
    strehls = [res.propagation.strehl_turbulence,
               res.propagation.strehl_jitter,
               res.propagation.strehl_thermal_blooming]
    labels = ["S_turb", "S_jit", "S_TB"]
    losses = [1 - s for s in strehls]
    x = np.arange(3)
    ax_pie.barh(x, strehls, color=["C0", "C2", "C3"], alpha=0.85)
    ax_pie.barh(x, losses, left=strehls, color="lightgray", alpha=0.5)
    ax_pie.set_yticks(x)
    ax_pie.set_yticklabels(labels)
    ax_pie.set_xlim(0, 1)
    ax_pie.set_xlabel("Strehl ratio")
    ax_pie.set_title("Bileşen Strehl katkıları")
    for i, s in enumerate(strehls):
        ax_pie.text(s + 0.02, i, f"{s:.3f}", va="center", fontsize=10)
    ax_pie.grid(axis="x", alpha=0.3)
    st.pyplot(fig_pie)
    plt.close(fig_pie)

# =====================================================================
# TAB 2 — Mesafe süpürme grafikleri
# =====================================================================
with tab2:
    max_range = st.slider("Max mesafe (m)", 500, 8000, 3000, 100,
                          key="range_max_sweep")
    ranges = np.linspace(100, max_range, 80)
    results = scenario.range_sweep(ranges)

    w_diff = np.array([r.propagation.w_diff   for r in results]) * 100
    w_LT   = np.array([r.propagation.w_LT     for r in results]) * 100
    S_tot  = np.array([r.propagation.strehl_total for r in results])
    S_turb = np.array([r.propagation.strehl_turbulence for r in results])
    S_jit  = np.array([r.propagation.strehl_jitter for r in results])
    S_TB   = np.array([r.propagation.strehl_thermal_blooming for r in results])
    T_atm  = np.array([r.propagation.transmission for r in results])
    I_pk   = np.array([r.peak_intensity_W_per_cm2 for r in results])
    TTD    = np.array([r.TTD for r in results])

    plt.rcParams.update({"font.size": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(hspace=0.32, wspace=0.28)

    ax = axes[0, 0]
    ax.plot(ranges, w_diff, label="Diffraction-limited", color="C0")
    ax.plot(ranges, w_LT,   label="Long-term (turb-broadened)",
            color="C3", linestyle="--")
    ax.set_xlabel("Mesafe (m)"); ax.set_ylabel("Spot radius w (cm)")
    ax.set_title("(a) Hedefte ışın spot boyutu")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(ranges, S_turb, label="S_turbulence", color="C0")
    ax.plot(ranges, S_jit,  label="S_jitter",     color="C2")
    ax.plot(ranges, S_TB,   label="S_thermal_blooming", color="C3")
    ax.plot(ranges, T_atm,  label="T_atm",        color="C8", linestyle=":")
    ax.plot(ranges, S_tot,  label="S_total",      color="k", linewidth=2.2)
    ax.set_xlabel("Mesafe (m)"); ax.set_ylabel("Strehl / Transmission")
    ax.set_ylim(0, 1.05)
    ax.set_title("(b) Yoğunluk azaltıcı bileşenler")
    ax.legend(loc="best", fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.semilogy(ranges, I_pk, color="C3")
    ax.axhline(1e3, color="gray", linestyle="--", linewidth=0.7)
    ax.axhline(1e4, color="gray", linestyle="--", linewidth=0.7)
    ax.text(ranges[-1]*0.5, 1.2e3, "1 kW/cm² (plastik melt)",
            color="gray", fontsize=8)
    ax.text(ranges[-1]*0.5, 1.2e4, "10 kW/cm² (CFRP/metal)",
            color="gray", fontsize=8)
    ax.set_xlabel("Mesafe (m)"); ax.set_ylabel("Peak intensity (W/cm²)")
    ax.set_title("(c) Hedefte peak intensity")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    ttd_plot = np.copy(TTD); ttd_plot[ttd_plot > 1e4] = np.nan
    ax.semilogy(ranges, ttd_plot, color="C1", linewidth=2)
    ax.axhline(5, color="gray", linestyle="--", linewidth=0.7)
    ax.text(ranges[0]+50, 5.5, "5 s angaje bütçesi",
            color="gray", fontsize=8)
    ax.set_xlabel("Mesafe (m)"); ax.set_ylabel("TTD (s)")
    ax.set_title(f"(d) Time-to-defeat — {target.name}")
    ax.grid(alpha=0.3, which="both")

    st.pyplot(fig)
    plt.close(fig)

    # Maksimum efektif mesafe (TTD ≤ 5s) hesapla
    valid = (TTD <= 5.0) & np.isfinite(TTD)
    if np.any(valid):
        max_eff_range = ranges[valid].max()
        st.success(f"✅ Bu konfigürasyonla **TTD ≤ 5s** koşulunda "
                   f"maksimum efektif mesafe: **{max_eff_range:.0f} m**")
    else:
        st.warning("⚠️ Bu konfigürasyonla incelenen mesafe aralığında "
                   "TTD ≤ 5s sağlanamıyor.")

# =====================================================================
# TAB 3 — Power × Range trade space
# =====================================================================
with tab3:
    st.markdown(
        f"Sabit parametreler: hedef **{target.name}** ({thickness_mm:.1f} mm), "
        f"{wavelength_label}, D={aperture_cm:.0f} cm, M²={M2}, "
        f"Cn²={cn2:.0e}, rüzgar={wind} m/s, "
        f"AO_turb={ao_turb}, AO_TB={ao_tb}")

    tc1, tc2 = st.columns(2)
    with tc1:
        max_power_kw = st.slider("Max güç (kW)", 5.0, 300.0, 100.0, 5.0,
                                 key="tradespace_pmax")
    with tc2:
        ts_max_range = st.slider("Max mesafe (m)", 500, 8000, 3000, 100,
                                 key="tradespace_rmax")

    n_grid = 36
    # Caching the heavy computation
    @st.cache_data(show_spinner="Trade space hesaplanıyor...")
    def compute_trade_space(power_max_kw, range_max_m,
                            wavelength, M2, aperture_d,
                            ext_t, ext_a, wind_v, turb_model_str,
                            cn2_v, hs, ht, hv_w,
                            jitter_v,
                            material_k, thickness_v,
                            ao_t, ao_b, nc_v):
        # Rebuild objects locally
        if turb_model_str == "constant":
            atm_l = Atmosphere(extinction_total=ext_t,
                               extinction_absorption=ext_a,
                               wind_speed=wind_v,
                               turbulence_model="constant",
                               cn2_constant=cn2_v)
        else:
            atm_l = Atmosphere(extinction_total=ext_t,
                               extinction_absorption=ext_a,
                               wind_speed=wind_v,
                               turbulence_model="hv57",
                               altitude_shooter=hs, altitude_target=ht,
                               hv_wind=hv_w)
        ptg_l = PointingSystem(jitter_rms=jitter_v * 1e-6)
        base_m = MATERIALS[material_k]
        target_l = base_m.__class__(**{**base_m.__dict__,
                                       "thickness": thickness_v / 1000})

        P_grid_local = np.logspace(np.log10(500),
                                    np.log10(power_max_kw * 1000), n_grid)
        L_grid_local = np.linspace(200, range_max_m, n_grid)
        ttd_local = np.zeros((n_grid, n_grid))
        for i, P in enumerate(P_grid_local):
            las = LaserSource(power=P, wavelength=wavelength,
                              M2=M2, aperture_diameter=aperture_d)
            sc = EngagementScenario(las, atm_l, ptg_l, target_l,
                                    blooming_critical_N=nc_v,
                                    ao_compensation_turbulence=ao_t,
                                    ao_compensation_blooming=ao_b)
            for j, L in enumerate(L_grid_local):
                ttd_local[i, j] = sc.evaluate(L).TTD
        return P_grid_local, L_grid_local, ttd_local

    turb_str = "constant" if turb_model == "sabit Cn²" else "hv57"
    P_grid, L_grid, TTD_grid = compute_trade_space(
        max_power_kw, ts_max_range, wavelength, M2, aperture_cm / 100,
        ext_total, ext_abs, wind, turb_str, cn2,
        h_shooter, h_target, hv_wind, jitter,
        material_key, thickness_mm, ao_turb, ao_tb, n_c)

    TTD_clip = np.clip(TTD_grid, 0.05, 1000)
    fig3, ax3 = plt.subplots(figsize=(9, 6.5))
    mesh = ax3.pcolormesh(L_grid, P_grid / 1e3, TTD_clip,
                          norm=LogNorm(vmin=0.1, vmax=300),
                          cmap="RdYlGn_r", shading="auto")
    fig3.colorbar(mesh, ax=ax3, label="TTD (s)")
    ctrs = ax3.contour(L_grid, P_grid / 1e3, TTD_clip,
                       levels=[0.5, 1, 2, 5, 10, 30, 100],
                       colors="black", linewidths=0.9, alpha=0.7)
    ax3.clabel(ctrs, inline=True, fmt="%g s", fontsize=8)
    c5 = ax3.contour(L_grid, P_grid / 1e3, TTD_clip, levels=[5],
                     colors="white", linewidths=2.5)
    ax3.set_xlabel("Mesafe (m)"); ax3.set_ylabel("Lazer gücü (kW)")
    ax3.set_yscale("log")
    ax3.set_title(f"Angaje envelope — beyaz çizgi: 5 s bütçe")
    st.pyplot(fig3)
    plt.close(fig3)

# =====================================================================
# TAB 4 — Türbülans modeli karşılaştırma
# =====================================================================
with tab4:
    st.markdown(
        f"**{laser.name}**, {power_kw} kW, hedef **{target.name}**, "
        f"@1500 m mesafe. Mevcut parametrelerde türbülans modellerinin "
        f"karşılaştırması.")

    L_eval = st.slider("Karşılaştırma mesafesi (m)", 500, 4000, 1500, 100,
                       key="turb_comp_range")

    rows = []
    configs = [
        ("Sabit Cn²=1e-16 (çok zayıf)", "constant", 1e-16, 5, 100, 21),
        ("Sabit Cn²=1e-15 (zayıf)",     "constant", 1e-15, 5, 100, 21),
        ("Sabit Cn²=1e-14 (orta)",      "constant", 1e-14, 5, 100, 21),
        ("Sabit Cn²=1e-13 (kuvvetli)",  "constant", 1e-13, 5, 100, 21),
        ("HV5/7 yatay @ 100 m AGL",     "hv57", 1e-14, 100, 100, 21),
        ("HV5/7 slant 5→500 m AGL",     "hv57", 1e-14, 5, 500, 21),
        ("HV5/7 slant 5→2000 m AGL",    "hv57", 1e-14, 5, 2000, 21),
    ]
    for label, model, cn2v, hs, ht, hvw in configs:
        if model == "constant":
            a = Atmosphere(extinction_total=ext_total,
                           extinction_absorption=ext_abs,
                           wind_speed=wind, turbulence_model="constant",
                           cn2_constant=cn2v)
        else:
            a = Atmosphere(extinction_total=ext_total,
                           extinction_absorption=ext_abs,
                           wind_speed=wind, turbulence_model="hv57",
                           altitude_shooter=hs, altitude_target=ht,
                           hv_wind=hvw)
        sc = EngagementScenario(laser, a, ptg, target,
                                blooming_critical_N=n_c,
                                ao_compensation_turbulence=ao_turb,
                                ao_compensation_blooming=ao_tb)
        r = sc.evaluate(L_eval)
        rows.append({
            "Senaryo": label,
            "r₀ (cm)": f"{r.propagation.fried_r0*100:.2f}",
            "D/r₀": f"{r.propagation.D_over_r0:.2f}",
            "S_turb": f"{r.propagation.strehl_turbulence:.3f}",
            "S_total": f"{r.propagation.strehl_total:.4f}",
            "I_peak (W/cm²)": f"{r.peak_intensity_W_per_cm2:.0f}",
            "TTD (s)": (f"{r.TTD:.2f}" if r.TTD < 1e4 else "∞"),
        })
    st.dataframe(rows, hide_index=True, use_container_width=True)

    st.info("💡 HV 5/7 modeli yüksek-irtifa türbülansını da içerir. "
            "Düşük irtifada yatay yollar için sabit Cn² yaklaşımı yeterlidir. "
            "Drone hedeflere doğru yukarı bakan slant path'larda HV daha doğrudur.")

# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------
with st.expander("ℹ️ Model ve kalibrasyon notları"):
    st.markdown("""
**Strehl ayrıştırması:** `S_total = S_turbulence × S_jitter × S_TB`

**Yoğunluk hesabı (hedefte):**
`I_peak = (2P / πw_d²) × T_atm × S_total`

**Diffraction-limited spot (focused beam):**
`w_d(L) = M² · λ · L / (π · a)`

**Türbülans Strehl (uncompensated):**
`S_turb = (1 + (D/r₀)^(5/3))^(-6/5)`

**Thermal blooming (Bradley-Hermann):**
`N_D = (2√2 · |dn/dT| · α_abs · P · L²) / (ρ · cp · v · w_d³)`
`S_TB = 1/(1 + (N_D/N_c)²)`

**Hedef termal yanıt (3 rejim — otomatik seçim):**
- Carslaw-Jaeger semi-infinite (kalın kabuk, hızlı eritme)
- Lumped capacity (ince kabuk, yavaş eritme)
- Burn-through enerji balansı (delme kriteri)

**AO kompanzasyonu:** Mevcut model uncompensated worst-case Strehl üretir;
AO parametreleri (0–1) bunu lift ederek gerçek sistemleri temsil eder.
""")
