# Sounding Rocket Preliminary Design and 3DOF/6DOF Flight Simulation

Course project for Space Mission Design (M.Tech, IIST). The task was a preliminary design review (PDR) of two solid rockets:

- **MESO-200**: a single-stage sounding rocket carrying a 6 kg payload to 60–80 km
- **VAYU-1**: a small model rocket to 1–2 km

Each vehicle is sized and checked subsystem by subsystem (propulsion, mass, aerodynamics, stability, structures, recovery), then flown in 3DOF and 6DOF simulations over a rotating, oblate Earth.

![MESO-200 layout](results/sounding_rocket/design/01_layout.png)

## Results

| | MESO-200 | VAYU-1 |
|---|---|---|
| Lift-off mass | 176.7 kg | 3.9 kg |
| Length × diameter | 4.59 m × 200 mm | 1.60 m × 78 mm |
| Motor | AP/HTPB/Al, 7-point star grain | KNSB, 4-segment BATES grain |
| Apogee (6DOF / 3DOF) | 68.2 / 68.4 km | 1.53 / 1.43 km |
| Max Mach | 4.43 | 0.69 |
| Max dynamic pressure | 792 kPa | 33 kPa |
| Min static margin (powered) | 2.2 calibres | 2.9 calibres |
| Motor case factor of safety (yield) | 2.04 | 7.2 |
| Fin flutter margin | 1.58 | 2.23 |
| Descent speed under main parachute | 7.7 m/s | 6.6 m/s |
| Landing distance from pad | 19.1 km (sea) | 0.4 km |

The descent speeds above include sideways drift from the design wind. The vertical speeds alone are about 5.8 m/s and 5.7 m/s.

The first sounding-rocket design reached only 28 km. It took six iterations to get to 68 km with all margins in place:

1. A longer grain and lighter structure fixed the low propellant mass fraction.
2. A slower-burning propellant cut the acceleration and the peak dynamic pressure.
3. Bigger fins restored stability at Mach 4.
4. Thicker fins raised the flutter margin from 1.20 to 1.58.
5. Halving the fin cant kept the spin rate away from the pitch frequency at max q.
6. A final grain-length tweak brought the apogee to 68 km.

## What's modelled

| Area | Model |
|---|---|
| Earth | WGS-84 ellipsoid, J2 gravity, Earth rotation |
| Atmosphere | US Standard Atmosphere 1976, simple wind profile |
| Motor | 0-D ballistics with burn rate r = aPⁿ; grain burn-back (analytic for BATES, distance transform for the star); isentropic nozzle |
| Aerodynamics | Barrowman normal force and centre of pressure with compressibility corrections; drag from skin friction, wave drag and base drag |
| 6DOF | 13 states (position, velocity, quaternion, body rates), RK45, launch rail, thrust misalignment, canted fins |
| 3DOF | Point mass flying along its air-relative velocity (gravity turn) |
| Descent | 3DOF with drogue and main parachutes, canopy inflation time, opening loads |
| Structures | Case hoop stress, flight loads at max q·α and max acceleration, shell buckling (NASA SP-8007), free-free bending modes, fin flutter (NACA TN-4197) |

## Running it

```bash
pip install -r requirements.txt
python main.py             # both rockets, about 30 s
python main.py sounding    # just one
```

Plots, a `summary.json` and CSV time histories are written to `results/<rocket>/`. All vehicle parameters are in `rocketsim/configs.py`.

## Layout

```
main.py                  runs everything
rocketsim/
  environment.py         Earth, gravity, atmosphere
  motor.py               propellants, grains, nozzle, thrust curve
  vehicle.py             geometry, mass properties, aerodynamics
  flight.py              rail, 6DOF, 3DOF, parachute descent, post-processing
  structures.py          case, loads, buckling, modes, flutter
  configs.py             the two rockets
  plots.py               all figures
results/                 output of the last run
```

## Selected plots

| | |
|---|---|
| ![](results/sounding_rocket/design/03_motor.png) | ![](results/sounding_rocket/design/04_aerodynamics.png) |
| ![](results/sounding_rocket/trajectory/04_altitude.png) | ![](results/sounding_rocket/trajectory/09_dynamic_pressure.png) |
| ![](results/sounding_rocket/design/05_stability.png) | ![](results/sounding_rocket/design/10_trajectory.png) |

## Limitations

This is a preliminary design, so several things are simplified:

- Aerodynamic coefficients are semi-empirical, not from CFD or wind-tunnel data.
- The motor model has no erosive burning or ignition transient, and the burn-rate constants are textbook values.
- The vehicle is treated as a rigid body. Jet damping and the rate of change of inertia are ignored.
- There is one nominal wind profile and no Monte Carlo dispersion yet.
- The descent is 3DOF. Under a parachute the attitude follows the velocity, and a proper 6DOF parachute model would need canopy data I don't have.

## References

- J. Barrowman, *The Practical Calculation of the Aerodynamic Characteristics of Slender Finned Vehicles*, 1967
- G. P. Sutton and O. Biblarz, *Rocket Propulsion Elements*
- NACA TN-4197 (fin flutter); NASA SP-8007 (shell buckling)
- R. Nakka, KNSB burn-rate data (nakka-rocketry.net)
- U.S. Standard Atmosphere, 1976
