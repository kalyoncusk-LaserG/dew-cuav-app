"""
============================================================================
Laser-Target Interaction Model for Directed Energy Weapons (DEW)
Counter-UAV Application
============================================================================

Physics modules included:
  - Gaussian beam propagation with M² beam quality, focused on target
  - Atmospheric extinction (Beer-Lambert) — transmission losses
  - Atmospheric turbulence (constant Cn² OR Hufnagel-Valley 5/7 profile)
  - Strehl ratio decomposition: S_total = S_turb * S_jitter * S_TB
  - Thermal blooming (Bradley-Hermann-type distortion number, CW + wind)
  - Target thermal response (Carslaw-Jaeger semi-infinite, lumped capacity,
    and energy-balance burn-through)

References (engineering approximations):
  Andrews & Phillips, "Laser Beam Propagation through Random Media", SPIE
  Smith, "Atmospheric Propagation of Radiation", IRIA/SPIE
  Perram et al., "Introduction to Laser Weapon Systems", DEPS
  Carslaw & Jaeger, "Conduction of Heat in Solids", OUP

Conventions:
  - SI units everywhere (m, s, kg, K, W, J, rad)
  - Beam radius w = 1/e² intensity radius (Gaussian)
  - Beam director focuses the beam on the target (typical DEW configuration)

Author: DEW analysis prototype
============================================================================
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.integrate import quad
from typing import Literal, Optional, Dict, List

PI = np.pi


# ============================================================================
#  LASER SOURCE
# ============================================================================
@dataclass
class LaserSource:
    """High-energy laser source parameters."""
    power: float                 # W, output power (CW)
    wavelength: float            # m
    M2: float = 1.2              # beam quality factor (1 = ideal)
    aperture_diameter: float = 0.20   # m, beam director exit aperture
    name: str = "Laser"

    @property
    def aperture_radius(self) -> float:
        return self.aperture_diameter / 2.0

    @property
    def wavenumber(self) -> float:
        return 2.0 * PI / self.wavelength

    def diffraction_radius(self, L: float) -> float:
        """
        Diffraction-limited beam radius (1/e²) at target range L,
        for a beam focused at L by a filled aperture of radius a.

            w_d(L) = M² * λ * L / (π * a)

        Valid in the far field of the focused waist (L >> π·w_d²/(M²λ)),
        which is typical for kilometer-range C-UAV engagements.
        """
        a = self.aperture_radius
        return self.M2 * self.wavelength * L / (PI * a)


# ============================================================================
#  ATMOSPHERE
# ============================================================================
@dataclass
class Atmosphere:
    """
    Atmospheric model.
      extinction_total      : total extinction (1/m), used for Beer-Lambert
      extinction_absorption : molecular absorption only (1/m), drives blooming
      wind_speed            : transverse wind across beam (m/s)
      turbulence_model      : 'constant' | 'hv57'
      cn2_constant          : Cn² value for 'constant' model (m^-2/3)
      hv_wind               : RMS upper-atmosphere wind, HV5/7 (m/s)
      hv_ground_cn2         : ground-level Cn² in HV5/7 (m^-2/3)
      altitude_shooter, altitude_target : AGL altitudes for slant path
      air_density, air_cp   : thermophysical properties of air
      dn_dT                 : refractive index temperature derivative
    """
    extinction_total: float = 1.0e-4         # 1/m  (~ 0.43 dB/km clear)
    extinction_absorption: float = 1.0e-5    # 1/m  (~ 0.04 dB/km, dry/clear)
    wind_speed: float = 5.0                  # m/s
    turbulence_model: Literal["constant", "hv57"] = "constant"
    cn2_constant: float = 5.0e-15            # m^-2/3  (moderate, daytime)
    hv_wind: float = 21.0                    # m/s
    hv_ground_cn2: float = 1.7e-14           # m^-2/3 (HV5/7 default)
    altitude_shooter: float = 5.0            # m AGL
    altitude_target: float = 200.0           # m AGL
    air_density: float = 1.225               # kg/m³
    air_cp: float = 1005.0                   # J/(kg·K)
    dn_dT: float = -1.0e-6                   # 1/K

    # --------------------------------------------------------------
    def cn2_profile(self, h: float) -> float:
        """Cn² at altitude h (m AGL)."""
        if self.turbulence_model == "constant":
            return self.cn2_constant
        # Hufnagel-Valley 5/7
        W = self.hv_wind
        A = self.hv_ground_cn2
        return (0.00594 * (W / 27.0) ** 2 * (h * 1e-5) ** 10 * np.exp(-h / 1000.0)
                + 2.7e-16 * np.exp(-h / 1500.0)
                + A * np.exp(-h / 100.0))

    def _path_h(self, s: float, L: float) -> float:
        """Altitude along slant path at distance s from shooter."""
        return self.altitude_shooter + (self.altitude_target - self.altitude_shooter) * s / L

    def transmission(self, L: float) -> float:
        """Beer-Lambert atmospheric transmission to range L."""
        return float(np.exp(-self.extinction_total * L))

    def integrate_cn2(self, L: float) -> float:
        """∫ Cn²(s) ds from 0 to L along slant path."""
        if self.turbulence_model == "constant":
            return self.cn2_constant * L
        val, _ = quad(lambda s: self.cn2_profile(self._path_h(s, L)), 0.0, L,
                      limit=200, epsabs=0, epsrel=1e-6)
        return val

    def fried_parameter(self, L: float, wavelength: float) -> float:
        """
        Fried coherence length r₀ (plane wave, slant path):
            r₀ = [0.423 k² ∫ Cn²(s) ds]^(-3/5)
        """
        k = 2.0 * PI / wavelength
        integral = self.integrate_cn2(L)
        if integral <= 0:
            return np.inf
        return (0.423 * k ** 2 * integral) ** (-3.0 / 5.0)

    def rytov_variance(self, L: float, wavelength: float) -> float:
        """
        Rytov variance σ_R² for plane wave (weak fluctuation theory).
        For constant Cn²: σ_R² = 1.23 Cn² k^(7/6) L^(11/6)
        For variable: replace Cn² with path-averaged value.
        """
        k = 2.0 * PI / wavelength
        cn2_avg = self.integrate_cn2(L) / max(L, 1e-9)
        return 1.23 * cn2_avg * k ** (7.0 / 6.0) * L ** (11.0 / 6.0)

    def path_averaged_cn2(self, L: float) -> float:
        return self.integrate_cn2(L) / max(L, 1e-9)


# ============================================================================
#  POINTING SYSTEM
# ============================================================================
@dataclass
class PointingSystem:
    """Beam director track/jitter performance."""
    jitter_rms: float = 5.0e-6     # rad, one-axis RMS pointing jitter
    boresight_error: float = 0.0   # rad, fixed bias (not used in Strehl)


# ============================================================================
#  PROPAGATION RESULT
# ============================================================================
@dataclass
class PropagationResult:
    range: float
    w_diff: float
    w_LT: float
    transmission: float
    fried_r0: float
    rytov_variance: float
    D_over_r0: float
    strehl_turbulence: float
    strehl_jitter: float
    strehl_thermal_blooming: float
    distortion_number: float
    strehl_total: float
    peak_intensity: float           # W/m²
    average_intensity: float        # W/m² (over beam area πw²)
    power_on_target: float          # W transmitted (atmosphere-corrected)


# ============================================================================
#  BEAM PROPAGATOR
# ============================================================================
class BeamPropagator:
    """
    Propagates a focused Gaussian beam through atmosphere and accumulates
    intensity-reducing effects via a Strehl-ratio decomposition.

    Effective peak intensity at target:
        I_peak(L) = (2 P) / (π w_d²(L))  *  T_atm(L)  *  S_total

        S_total = S_turbulence * S_jitter * S_thermal_blooming
    """

    def __init__(self, laser: LaserSource, atmosphere: Atmosphere,
                 pointing: PointingSystem,
                 blooming_critical_N: float = 500.0,
                 ao_compensation_turbulence: float = 0.0,
                 ao_compensation_blooming: float = 0.0):
        """
        blooming_critical_N : empirical N_D value at which thermal blooming
            Strehl = 0.5. The raw Bradley-Hermann formula produces large
            absolute distortion numbers (hundreds-to-thousands) for kW-class
            CW lasers over km ranges; this parameter normalizes the response
            to give engineering-meaningful Strehl curves. Reduce for more
            severe blooming sensitivity, increase for less.
        ao_compensation_turbulence : 0 (no AO) to 1 (perfect AO). Lifts the
            uncompensated turbulence Strehl toward 1. Typical kW-class HEL
            with AO: 0.5–0.8.
        ao_compensation_blooming : same idea, applied to S_TB. Typically
            harder to compensate than turbulence; 0.2–0.5 realistic.
        """
        self.laser = laser
        self.atmosphere = atmosphere
        self.pointing = pointing
        self.blooming_critical_N = blooming_critical_N
        self.ao_comp_turb = float(np.clip(ao_compensation_turbulence, 0, 1))
        self.ao_comp_TB = float(np.clip(ao_compensation_blooming, 0, 1))

    # --------------------------------------------------------------
    def propagate(self, L: float) -> PropagationResult:
        las = self.laser
        atm = self.atmosphere
        ptg = self.pointing
        k = las.wavenumber

        # 1) Diffraction-limited spot at target ----------------------
        w_d = las.diffraction_radius(L)

        # 2) Atmospheric transmission -------------------------------
        T_atm = atm.transmission(L)

        # 3) Turbulence ---------------------------------------------
        r0 = atm.fried_parameter(L, las.wavelength)
        sigma_R2 = atm.rytov_variance(L, las.wavelength)
        # Coherence-limited beam spread for long-term spot:
        w_turb_spread = 2.0 * L / (k * r0)
        w_LT = float(np.sqrt(w_d ** 2 + w_turb_spread ** 2))
        # Strehl from uncompensated turbulence over aperture D:
        D = las.aperture_diameter
        D_over_r0 = D / r0 if r0 > 0 else np.inf
        S_turb_raw = (1.0 + D_over_r0 ** (5.0 / 3.0)) ** (-6.0 / 5.0)
        # Apply AO compensation (lift toward 1):
        S_turb = S_turb_raw + (1.0 - S_turb_raw) * self.ao_comp_turb

        # 4) Jitter --------------------------------------------------
        # Convert angular jitter to position jitter at target plane
        sigma_jit_pos = L * ptg.jitter_rms
        # Strehl factor for Gaussian beam with Gaussian jitter:
        #   I_peak_ratio = w_d² / (w_d² + 2σ²)
        S_jitter = w_d ** 2 / (w_d ** 2 + 2.0 * sigma_jit_pos ** 2)

        # 5) Thermal blooming (Bradley-Hermann-type) ----------------
        v = max(atm.wind_speed, 0.1)   # avoid div by zero
        N_D = ((2.0 * np.sqrt(2.0)) * abs(atm.dn_dT) *
               atm.extinction_absorption * las.power * L ** 2) / \
              (atm.air_density * atm.air_cp * v * w_d ** 3)
        S_TB_raw = 1.0 / (1.0 + (N_D / self.blooming_critical_N) ** 2)
        # Apply AO compensation:
        S_TB = S_TB_raw + (1.0 - S_TB_raw) * self.ao_comp_TB

        # 6) Total Strehl and intensity -----------------------------
        S_total = S_turb * S_jitter * S_TB
        I0_ideal = 2.0 * las.power / (PI * w_d ** 2)   # ideal Gaussian peak
        I_peak = I0_ideal * T_atm * S_total
        I_avg = (las.power * T_atm * S_total) / (PI * w_d ** 2)
        P_on_tgt = las.power * T_atm

        return PropagationResult(
            range=L, w_diff=w_d, w_LT=w_LT,
            transmission=T_atm, fried_r0=r0, rytov_variance=sigma_R2,
            D_over_r0=D_over_r0,
            strehl_turbulence=S_turb,
            strehl_jitter=S_jitter,
            strehl_thermal_blooming=S_TB,
            distortion_number=N_D,
            strehl_total=S_total,
            peak_intensity=I_peak,
            average_intensity=I_avg,
            power_on_target=P_on_tgt,
        )


# ============================================================================
#  TARGET MATERIAL DATABASE
# ============================================================================
@dataclass
class TargetMaterial:
    """Thermal/optical properties of a target material."""
    name: str
    absorptivity: float                # at the laser wavelength (0–1)
    density: float                     # kg/m³
    specific_heat: float               # J/(kg·K)
    thermal_conductivity: float        # W/(m·K)
    melt_or_decomp_temperature: float  # K
    latent_heat_fusion: float = 0.0    # J/kg
    latent_heat_vaporization: float = 0.0  # J/kg
    thickness: float = 0.002           # m (skin thickness, default 2 mm)
    initial_temperature: float = 293.0 # K

    @property
    def thermal_diffusivity(self) -> float:
        return self.thermal_conductivity / (self.density * self.specific_heat)


# Representative drone materials (engineering estimates at ~1 μm) ---------
MATERIALS: Dict[str, TargetMaterial] = {
    "aluminum_6061": TargetMaterial(
        name="Aluminum 6061 (polished)",
        absorptivity=0.10,                # very reflective at 1 μm
        density=2700, specific_heat=900, thermal_conductivity=167,
        melt_or_decomp_temperature=925,   # K
        latent_heat_fusion=397e3,
        latent_heat_vaporization=10.8e6,
        thickness=0.0015,
    ),
    "aluminum_painted": TargetMaterial(
        name="Aluminum (painted/anodised)",
        absorptivity=0.50,
        density=2700, specific_heat=900, thermal_conductivity=167,
        melt_or_decomp_temperature=925,
        latent_heat_fusion=397e3,
        thickness=0.0015,
    ),
    "cfrp": TargetMaterial(
        name="Carbon Fiber Composite",
        absorptivity=0.85,
        density=1600, specific_heat=1050, thermal_conductivity=5,
        melt_or_decomp_temperature=600,   # epoxy decomposition
        thickness=0.002,
    ),
    "abs_plastic": TargetMaterial(
        name="ABS Plastic",
        absorptivity=0.90,
        density=1050, specific_heat=1500, thermal_conductivity=0.17,
        melt_or_decomp_temperature=378,
        latent_heat_fusion=120e3,
        thickness=0.003,
    ),
    "pc_plastic": TargetMaterial(
        name="Polycarbonate",
        absorptivity=0.90,
        density=1200, specific_heat=1200, thermal_conductivity=0.20,
        melt_or_decomp_temperature=420,
        latent_heat_fusion=130e3,
        thickness=0.003,
    ),
}


# ============================================================================
#  TARGET INTERACTION
# ============================================================================
class TargetInteraction:
    """
    Computes target heating response to a constant absorbed flux q = α_t·I.

    Three time-to-defeat estimates are provided; the user picks based on
    geometry and damage criterion:

      TTD_semi_infinite : surface reaches T_melt assuming thick slab
                          (Carslaw-Jaeger 1D semi-infinite solution)
      TTD_lumped        : entire skin reaches T_melt assuming thin skin
                          (uniform temperature lumped capacity)
      TTD_burn_through  : energy balance — enough energy delivered to
                          melt (and optionally vaporise) entire skin
                          thickness; usually the relevant 'kill' metric
                          for drone structural panels
    """

    @staticmethod
    def evaluate(material: TargetMaterial, intensity: float,
                 include_vaporization: bool = False) -> Dict:
        q = material.absorptivity * intensity        # W/m² absorbed
        result = {"absorbed_flux": q}
        if q <= 0:
            result.update(dict(TTD_semi_infinite=np.inf, TTD_lumped=np.inf,
                               TTD_burn_through=np.inf, regime="no_flux"))
            return result

        dT = material.melt_or_decomp_temperature - material.initial_temperature
        k = material.thermal_conductivity
        kappa = material.thermal_diffusivity
        rho = material.density
        cp = material.specific_heat
        d = material.thickness

        # Carslaw-Jaeger semi-infinite, constant surface flux:
        #   T_surf(t) - T0 = (2 q / k) · √(κ t / π)
        # solve for t when T_surf = T_melt:
        t_semi = (PI / 4.0) * (dT * k / q) ** 2 / kappa

        # Lumped capacity (whole skin uniform):
        t_lumped = dT * rho * cp * d / q

        # Time for thermal diffusion to reach back surface:
        t_back = d ** 2 / kappa

        # Choose regime
        if t_semi < 0.25 * t_back:
            regime = "semi_infinite"
        elif t_lumped > t_back:
            regime = "lumped_capacity"
        else:
            regime = "transition"

        # Burn-through (energy balance per unit area):
        E_melt = rho * d * (cp * dT + material.latent_heat_fusion)
        if include_vaporization:
            E_melt += rho * d * material.latent_heat_vaporization
        t_burn = E_melt / q

        # Fluence delivered at burn-through (J/cm²):
        fluence = E_melt / 1e4

        result.update({
            "TTD_semi_infinite": t_semi,
            "TTD_lumped": t_lumped,
            "TTD_burn_through": t_burn,
            "back_diffusion_time": t_back,
            "regime": regime,
            "energy_per_area_J_per_m2": E_melt,
            "energy_per_area_J_per_cm2": fluence,
        })
        return result


# ============================================================================
#  ENGAGEMENT SCENARIO
# ============================================================================
@dataclass
class EngagementResult:
    range: float
    target_name: str
    propagation: PropagationResult
    thermal: Dict

    @property
    def TTD(self) -> float:
        return self.thermal["TTD_burn_through"]

    @property
    def peak_intensity_W_per_cm2(self) -> float:
        return self.propagation.peak_intensity / 1e4

    def summary(self) -> str:
        p = self.propagation
        s = (f"--- Engagement @ {self.range:.0f} m vs {self.target_name} ---\n"
             f"  Spot radius (diff. / long-term): "
             f"{p.w_diff*100:.2f} cm / {p.w_LT*100:.2f} cm\n"
             f"  Atmospheric transmission       : {p.transmission*100:.1f} %\n"
             f"  Fried r₀                       : {p.fried_r0*100:.1f} cm  "
             f"(D/r₀ = {p.D_over_r0:.2f})\n"
             f"  Rytov σ_R²                     : {p.rytov_variance:.3f}\n"
             f"  Strehl  S_turb / S_jit / S_TB  : "
             f"{p.strehl_turbulence:.3f} / {p.strehl_jitter:.3f} / "
             f"{p.strehl_thermal_blooming:.3f}\n"
             f"  Distortion number  N_D         : {p.distortion_number:.2f}\n"
             f"  TOTAL Strehl                   : {p.strehl_total:.4f}\n"
             f"  Peak intensity at target       : "
             f"{self.peak_intensity_W_per_cm2:.1f} W/cm²\n"
             f"  Absorbed flux                  : "
             f"{self.thermal['absorbed_flux']/1e4:.1f} W/cm²\n"
             f"  Burn-through TTD               : "
             f"{self.thermal['TTD_burn_through']:.2f} s "
             f"(regime: {self.thermal['regime']})\n"
             f"  Required fluence               : "
             f"{self.thermal['energy_per_area_J_per_cm2']:.0f} J/cm²")
        return s


class EngagementScenario:
    """Top-level scenario: laser × atmosphere × pointing × target."""

    def __init__(self, laser: LaserSource, atmosphere: Atmosphere,
                 pointing: PointingSystem, target: TargetMaterial,
                 blooming_critical_N: float = 500.0,
                 ao_compensation_turbulence: float = 0.0,
                 ao_compensation_blooming: float = 0.0):
        self.propagator = BeamPropagator(laser, atmosphere, pointing,
                                          blooming_critical_N,
                                          ao_compensation_turbulence,
                                          ao_compensation_blooming)
        self.target = target
        self.laser = laser

    def evaluate(self, L: float, include_vaporization: bool = False
                 ) -> EngagementResult:
        prop = self.propagator.propagate(L)
        thermal = TargetInteraction.evaluate(self.target, prop.peak_intensity,
                                              include_vaporization)
        return EngagementResult(L, self.target.name, prop, thermal)

    def range_sweep(self, L_array, include_vaporization: bool = False
                    ) -> List[EngagementResult]:
        return [self.evaluate(L, include_vaporization) for L in L_array]

    def required_power_for_ttd(self, L: float, max_ttd: float,
                               P_min: float = 100.0, P_max: float = 1e6,
                               tol: float = 1e-2) -> Optional[float]:
        """
        Binary search for the minimum laser power that achieves
        burn-through within max_ttd seconds at range L.
        Returns None if P_max is insufficient.
        """
        original_power = self.laser.power
        # Quick check at P_max
        self.laser.power = P_max
        if self.evaluate(L).TTD > max_ttd:
            self.laser.power = original_power
            return None
        # Quick check at P_min
        self.laser.power = P_min
        if self.evaluate(L).TTD <= max_ttd:
            self.laser.power = original_power
            return P_min
        # Binary search
        lo, hi = P_min, P_max
        while (hi - lo) / hi > tol:
            mid = 0.5 * (lo + hi)
            self.laser.power = mid
            if self.evaluate(L).TTD <= max_ttd:
                hi = mid
            else:
                lo = mid
        self.laser.power = original_power
        return hi
