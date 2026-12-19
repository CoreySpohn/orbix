# Changelog

## [6.0.1](https://github.com/CoreySpohn/orbix/compare/v6.0.0...v6.0.1) (2026-12-19)


### Bug Fixes

* **charts:** implicit-function derivative for the chi-four inverse CDF bisection ([8f75993](https://github.com/CoreySpohn/orbix/commit/8f75993786cdd8f9ad2d1e9102d42f8b857cc832))
* **lambert:** differentiate the minimum and selected transfer root implicitly ([76825a1](https://github.com/CoreySpohn/orbix/commit/76825a183955b228a3c9ce148e2dcf6b26eaf091))
* **orbix:** keep float32 angle wraps inside their half-open range ([718ede5](https://github.com/CoreySpohn/orbix/commit/718ede51d24ef4fef5aebc79ec5aa25285a7436f))

## [6.0.0](https://github.com/CoreySpohn/orbix/compare/v5.0.0...v6.0.0) (2026-11-28)


### ⚠ BREAKING CHANGES

* **orbit:** decide radial and parabolic states within roundoff and enforce the precision guard
* **orbix:** close Kepler, orbit, sky geometry, clock and observatory forwards at their working precision
* **orbix:** derive orbit and star-mass walls from the current laws, with traced wall flags
* **orbix:** decide supports, walls, gauges and sheets the same way in both precision lanes; block inference requires float64
* **system:** Ephemeris takes a static batch_ndim (default 0, one system) and refuses a dist_pc whose shape is not exactly that batch shape, so a distance history is no longer accepted. state_vector_to_keplerian tests degeneracy relative to the scale of the state, so its circular, equatorial and parabolic branches no longer depend on the units; a face-on state now has an exact zero inclination (was 4.47e-4 rad), and a circular inclined body near its node keeps its anomaly (was clipped to 4.47e-4 rad). Adds barycentric_to_jacobi and System.from_cartesian.
* **system:** a block with a row beyond the orbit's planet count now raises ValueError instead of clamping or dropping the write; draws from an OrbitLaw whose parameters have shape (1,) are now independent per planet (they were one shared draw). Drop or correct such rows, and re-run fits that relied on the shared draw.
* **observatory:** position_ecliptic, planet_position_ecliptic, planet_position_equatorial, earth_position_ecliptic, earth_position_equatorial and is_observable take (epoch, time_d) in place of an MJD; epoch_mjd is host-only and returns float64 NumPy; ObservatoryL2Halo keeps its equinox and period as static fields, so its pytree has only the interpolators as leaves
* **system:** a block whose law bounds the size names that coordinate mapped_ln_a_AU or mapped_ln_n_rad_per_d instead of logit_ln_a_AU or logit_ln_n_rad_per_d; the sort position among the chart's names is unchanged.
* **system:** SkyFrame.time_d takes jd=, mjd= or an object with jd1 and jd2
* **observatory:** remove the temperature_K field, owned by optixstuff WarmEmission
* **observatory:** remove overhead_multi, overhead_fixed_s and stability_fact fields
* **system:** one home for kepler solvers, export rotate helpers, constant from hwoutils
* **system:** line_of_sight_branch is now line_of_sight_sheet; ThieleInnesChart(branch=) is now ThieleInnesChart(sheet=); sky_block_to_frame(branch=) is now sky_block_to_frame(sheet=); reflect_line_of_sight(orbits, row) is now reflect_line_of_sight(orbits, planet).

### Features

* **observatory:** remove the temperature_K field, owned by optixstuff WarmEmission ([2310a1e](https://github.com/CoreySpohn/orbix/commit/2310a1e7cb8ad82e2e39c2d8584d01635b65a62e))
* **observatory:** take epoch and relative days instead of an absolute MJD ([52bae78](https://github.com/CoreySpohn/orbix/commit/52bae7812ed5997b4eeb164673fd9f8d6c37c2db))
* **system:** add SkyPositionBlock to free planet sky offsets at one time ([b127e37](https://github.com/CoreySpohn/orbix/commit/b127e37ccc18e6e0a441ceb6b4cec5b52ac63b76))
* **system:** build Jacobi chains from Cartesian states ([3182dea](https://github.com/CoreySpohn/orbix/commit/3182dea6546ab3d01c92c022cfca4109e7508501))
* **system:** one home for kepler solvers, export rotate helpers, constant from hwoutils ([0b189da](https://github.com/CoreySpohn/orbix/commit/0b189da009b4d4370d0f7d1b4bdade3c289ab1b0))
* **system:** orbit laws report their edges and orbit blocks list the walls their charts do not map ([c363e0e](https://github.com/CoreySpohn/orbix/commit/c363e0ebd1adf2767705e8827ae7d410f59c37c1))
* **system:** SkyFrame.time_d takes jd=, mjd= or an object with jd1 and jd2 ([53e819b](https://github.com/CoreySpohn/orbix/commit/53e819b6512ad1d5f86c6571d58d79c548923c45))
* **system:** System declares its orbits tied to the star and planet masses ([868c67c](https://github.com/CoreySpohn/orbix/commit/868c67c583d0df72ca213891af1f82b880c667ae))


### Bug Fixes

* **equations:** nondimensionalize the state so float32 SI derivatives stay exact ([041677a](https://github.com/CoreySpohn/orbix/commit/041677a41b7162c1a00bfdccb6c34d0146639184))
* **equations:** normalize before products so float32 elements stay finite ([62d2869](https://github.com/CoreySpohn/orbix/commit/62d28690abfe8aeb486d75b7d114876c53da7535))
* **equations:** recover orbit angles with a guarded atan2 for float32 derivatives ([f6147cb](https://github.com/CoreySpohn/orbix/commit/f6147cbe90faf0b95bef32c46b7146021be58654))
* **kepler:** recover the phase of a subnormal mean anomaly under flush-to-zero ([801b5a8](https://github.com/CoreySpohn/orbix/commit/801b5a8802053d5e06edb73a760b84ec16955fb0))
* **observatory:** reduce time_d modulo the halo period before adding the phase ([41c2d07](https://github.com/CoreySpohn/orbix/commit/41c2d07d091fe650b88b064e1f6f8d45fae6caf5))
* **orbit:** decide radial and parabolic states within roundoff and enforce the precision guard ([1c96e3d](https://github.com/CoreySpohn/orbix/commit/1c96e3d3c6e6c41bd0d5cb2cc8ca675e85b34a3c))
* **orbix:** close Kepler, orbit, sky geometry, clock and observatory forwards at their working precision ([2cbce53](https://github.com/CoreySpohn/orbix/commit/2cbce5354f72a0853787d8dbf1ccad509de9d2ce))
* **orbix:** decide supports, walls, gauges and sheets the same way in both precision lanes; block inference requires float64 ([655e026](https://github.com/CoreySpohn/orbix/commit/655e02683eacf14f8c2ba9084945eb2aadf7e73d))
* **orbix:** derive orbit and star-mass walls from the current laws, with traced wall flags ([a0caea9](https://github.com/CoreySpohn/orbix/commit/a0caea97d465ddfd1dce2615c3812afecbc20ff1))
* **system:** a negative size edge is no wall, tied fields are read-only and the docstrings state the hull and mass-wall rules ([25883b0](https://github.com/CoreySpohn/orbix/commit/25883b026767869a6e54d6145e915661001e7408))
* **system:** a size edge at or below zero is clipped at zero before the log, so the mapped size has an open lower end instead of NaN ([e388ed7](https://github.com/CoreySpohn/orbix/commit/e388ed7d582254a4cd49f009dda1da211569ee82))
* **system:** a size law whose support starts at zero maps its upper edge by a softplus instead of reading NaN everywhere ([2a60016](https://github.com/CoreySpohn/orbix/commit/2a6001667418b500fbc9682134f7c58938bcefde))
* **system:** check the ephemeris vector rank before the batch rank ([e830c3e](https://github.com/CoreySpohn/orbix/commit/e830c3e7d1811fa29255e7d5e8d2400bf12c1b48))
* **system:** draw batched laws once per element and refuse vector-event laws ([c4cbb40](https://github.com/CoreySpohn/orbix/commit/c4cbb4034553827c8c36b5e5709ecafe2ed041be))
* **system:** draw each planet independently and refuse block rows past the planet count ([998f3e7](https://github.com/CoreySpohn/orbix/commit/998f3e713b152ee912cbe8d0a787618f11152777))
* **system:** draw laws through the sample shape rule and refuse laws that break it ([45edc48](https://github.com/CoreySpohn/orbix/commit/45edc487278f0cfcd25e0149120618aa13353802))
* **system:** draw parameter-free laws and mixtures per planet and check rows in every block call ([5fb6107](https://github.com/CoreySpohn/orbix/commit/5fb61072902a9eefa81cfc633cd88cb47b4daaf1))
* **system:** mark a zero sky separation NaN with a safe gradient and document the outer rows ([f88a329](https://github.com/CoreySpohn/orbix/commit/f88a329e4b234d8dad2515dae035da1311babd2e))
* **system:** name a mapped size coordinate mapped_ rather than logit_, since a size law from zero maps it by a softplus ([1325a84](https://github.com/CoreySpohn/orbix/commit/1325a847065907b9473e3b6f02a97321f422e873))
* **system:** take one Cartesian epoch per system and derive the ephemeris batch rank ([51049a7](https://github.com/CoreySpohn/orbix/commit/51049a728256b7d2382fcece29559655f02ea5e3))


### Code Refactoring

* **observatory:** remove overhead_multi, overhead_fixed_s and stability_fact fields ([710f387](https://github.com/CoreySpohn/orbix/commit/710f387b3bd8d3b0aadbd5145f408acfc4133618))
* **system:** name the line-of-sight sign a sheet and the reflected planet an index ([80ab3de](https://github.com/CoreySpohn/orbix/commit/80ab3de867cbb9c353317997bac7d6dd7428651c))

## [5.0.0](https://github.com/CoreySpohn/orbix/compare/v4.2.0...v5.0.0) (2026-11-19)


### ⚠ BREAKING CHANGES

* expose sky_block_geometry as the public projected-orbit scale and gap
* **viz:** remove legacy viz keywords; time_d only
* delete the Lambert phase copies and add quaternion rotation from an axis and angle
* remove the angle-field orbit class and the positional eccentric-anomaly solvers

### Features

* expose sky_block_geometry as the public projected-orbit scale and gap ([73cb76e](https://github.com/CoreySpohn/orbix/commit/73cb76eedc81bbee6449b0f25bd7494b5eb7047c))
* expose the disk map, periapsis chart shape and line-of-sight branch ([0565a6f](https://github.com/CoreySpohn/orbix/commit/0565a6fc6064c69a8ab03e270c7fe6439322be5c))
* invert Thiele-Innes constants to Campbell elements ([a731568](https://github.com/CoreySpohn/orbix/commit/a731568b74974a79a191637cef4916cc9b29ee76))
* **observatory:** observability at day offsets from an epoch and summarized over an interval ([bc01fcc](https://github.com/CoreySpohn/orbix/commit/bc01fcc0f8766ba4daf99b3a8d8d789d18a14ca5))
* remove the angle-field orbit class and the positional eccentric-anomaly solvers ([3cd51b8](https://github.com/CoreySpohn/orbix/commit/3cd51b88773dc08d6a71a3f27d741e25115bea17))
* **system:** the linear map and in-plane basis of an orbit, a Thiele-Innes chart and a conditional linear fit ([12651f3](https://github.com/CoreySpohn/orbix/commit/12651f3d102912d09cb1f48c1e0211b1a9686b54))


### Bug Fixes

* require the hwoutils release that carries the epoch type ([9419545](https://github.com/CoreySpohn/orbix/commit/9419545363a951dcf2c1418763f06aabd9253f9d))


### Code Refactoring

* delete the Lambert phase copies and add quaternion rotation from an axis and angle ([c9b1485](https://github.com/CoreySpohn/orbix/commit/c9b148555c8f940bd0605f617936ce14ab891ab4))
* **viz:** remove legacy viz keywords; time_d only ([63d90e9](https://github.com/CoreySpohn/orbix/commit/63d90e9560258b8cb1c045f6bdb9bb68b86d0a93))

## [4.2.0](https://github.com/CoreySpohn/orbix/compare/v4.1.0...v4.2.0) (2026-11-16)


### Features

* **system:** leading batch dimensions on the system, with ordered sums that make trailing zero-mass bodies bitwise inert ([acae82f](https://github.com/CoreySpohn/orbix/commit/acae82fa3df92ebbc57aea41dcb8d81f56ee88fe))

## [4.1.0](https://github.com/CoreySpohn/orbix/compare/v4.0.0...v4.1.0) (2026-11-16)


### Features

* a non-singular Kepler function in eccentric longitude with implicit derivatives and solver strategies ([0e9c214](https://github.com/CoreySpohn/orbix/commit/0e9c214146868d2798e5d8b7228466ccf0de573b))
* a non-singular orbit state, a Jacobi system and a solve-once ephemeris in orbix.system ([43f96bf](https://github.com/CoreySpohn/orbix/commit/43f96bfe71d478fbc92ecbe451e53990bc328ad7))
* a position-and-velocity orbit chart with a closed-form volume, for short arcs ([bdb724d](https://github.com/CoreySpohn/orbix/commit/bdb724d7dfaf67ee3f9910869a4c74bd729ee133))
* orbit charts with closed-form volumes against one reference measure ([388fefb](https://github.com/CoreySpohn/orbix/commit/388fefb9443c809659e0abb7ea840e7174f4d66b))
* **system:** frame orbit from cosines and sines of the classical angles; perifocal rates ([73549c2](https://github.com/CoreySpohn/orbix/commit/73549c294ba23704eda0f08b669d14d71ecb617b))
* **system:** orbit-plane coordinates and plane basis of a frame orbit ([736cb6f](https://github.com/CoreySpohn/orbix/commit/736cb6f7ac55fb9b55802e8bb04cc926d02cb2aa))
* the frame chart holds its gauge length near one by default, keeping orientations uniform ([0b5409b](https://github.com/CoreySpohn/orbix/commit/0b5409b658681ffca7f1cbc38c7a7d9253cc80fb))
* total-mass propagation, velocity, position angle, stellar reflex and radial velocity on KeplerianOrbit ([0c3b770](https://github.com/CoreySpohn/orbix/commit/0c3b7704b75f99b7a0138b2baccfe86f27150106))


### Bug Fixes

* the Markley solver traces in float32 and the grid solvers return the dtype of their inputs ([4e83d00](https://github.com/CoreySpohn/orbix/commit/4e83d001644e390fb19c2fdb843467d89bbdeb89))

## [4.0.0](https://github.com/CoreySpohn/orbix/compare/v3.0.0...v4.0.0) (2026-11-13)


### ⚠ BREAKING CHANGES

* the time argument is time_jd

### Code Refactoring

* the time argument is time_jd ([272453b](https://github.com/CoreySpohn/orbix/commit/272453b3cbb484c5b57358c7cac8e8f3adf05512))

## [3.0.0](https://github.com/CoreySpohn/orbix/compare/v2.0.0...v3.0.0) (2026-11-04)


### ⚠ BREAKING CHANGES

* **orbit:** position_arcsec keeps its (ra, dec) return order, but the numbers swap relative to 2.x. The first value is now the east offset and the second the north offset; 2.x returned the north offset first. Anything fitted to or plotted from 2.x position_arcsec output must be converted with i' = 180 deg - i and Omega' = (90 deg - Omega) mod 360, or refit.
* **orbit:** raw propagate positions and velocities are now (east, north, away); they were (north, east, away). state_vector_to_keplerian expects (east, north, away) input. position_arcsec order and orbital elements are unchanged.

### Bug Fixes

* **orbit:** return position_arcsec as (east, north) and document the north-east-away frame ([bdcde92](https://github.com/CoreySpohn/orbix/commit/bdcde92390a7ddbc1898e14af90ba21ca91c15fd))
* **orbit:** return propagate rows in the right-handed (east, north, away) frame ([be5326e](https://github.com/CoreySpohn/orbix/commit/be5326e44213c5e4035ff9eb2c6ecb9ce696c657))
* **orbit:** state that position_arcsec keeps its (ra, dec) order while the numbers swap relative to 2.x ([8a99b58](https://github.com/CoreySpohn/orbix/commit/8a99b58f243225ad967499ad30e63adc5c46478a))
* **orbix:** guard tiny eccentricities against reciprocal overflow ([585d237](https://github.com/CoreySpohn/orbix/commit/585d2373e65c4977d4c24948a356eb6db032a5d7))
* **orbix:** handle empty orbit tracks without drawing ([c5ce21b](https://github.com/CoreySpohn/orbix/commit/c5ce21b0fca5eb292c68605f63a2f2f5474028e6))
* **orbix:** make linear Kepler interpolation continuous ([504fa9b](https://github.com/CoreySpohn/orbix/commit/504fa9b9295e5433b11e6104761f8893a0ed4e0a))
* **orbix:** narrow animation times when a label exists ([153df0a](https://github.com/CoreySpohn/orbix/commit/153df0ae3f6cece1ffb45ca3922e7c0fd9a81e88))
* **orbix:** recover anomaly axes without clipping bias ([a5841ee](https://github.com/CoreySpohn/orbix/commit/a5841eeee7e5b058b21032be5e25b6a4759583f4))

## [2.0.0](https://github.com/CoreySpohn/orbix/compare/v1.2.0...v2.0.0) (2026-10-12)


### ⚠ BREAKING CHANGES

* **viz:** prepare sky tracks for shared renderers

### Features

* **kepler:** add a table-free Markley solver with implicit derivatives ([886bec0](https://github.com/CoreySpohn/orbix/commit/886bec02b6dfda444cf78a84710e1aadc2a2f150))
* **viz:** prepare sky tracks for shared renderers ([84fd1ef](https://github.com/CoreySpohn/orbix/commit/84fd1ef7dd7fdb51fd0751cef4afd7f75f80dabd))


### Bug Fixes

* **viz:** accept a quarter-step clock rounding when no precision is exact ([67a3822](https://github.com/CoreySpohn/orbix/commit/67a3822eee0ed7b8474768a7b3b91acf3d048861))
* **viz:** keep per-track colors on sky tracks ([693e5da](https://github.com/CoreySpohn/orbix/commit/693e5da6be5b55372bd7ae8b7a4d0b63733ee3af))
* **viz:** print exact clock offsets, take clock_fmt, and weight heads ([022f04a](https://github.com/CoreySpohn/orbix/commit/022f04ac45b6d121f95a42a309b250fd44f94674))
* **viz:** weight the star and observations at the top track weight so heads fade with their paths ([b190d40](https://github.com/CoreySpohn/orbix/commit/b190d40e2ec876ca5fafd3975485c3268e294cd7))


### Performance Improvements

* **kepler:** select the reduced angle before the trig polynomial and gather RPP coefficients once ([02d71da](https://github.com/CoreySpohn/orbix/commit/02d71dae0984e3e36f58ae70d502ab7703257362))

## [1.2.0](https://github.com/CoreySpohn/orbix/compare/v1.1.0...v1.2.0) (2026-08-28)


### Features

* **viz:** forward trail's depth cue and drop the fat per-point beads ([7cabf68](https://github.com/CoreySpohn/orbix/commit/7cabf686eaf8c04b87c0f9737bba3dd807f0c788))

## [1.1.0](https://github.com/CoreySpohn/orbix/compare/v1.0.0...v1.1.0) (2026-08-28)


### Features

* add from_period constructor and a default Kepler trig solver ([8f9424c](https://github.com/CoreySpohn/orbix/commit/8f9424c04462e8a0707224563777093036675c63))
* **viz:** add a rotate camera sweep to animate_orbit ([9ac7aef](https://github.com/CoreySpohn/orbix/commit/9ac7aef3331a73257875abdfd3fb1770bf9dc1a6))
* **viz:** add plot_sky_track, plot_orbit, and animate_orbit on eyepiece ([b9b73f9](https://github.com/CoreySpohn/orbix/commit/b9b73f9d5f097cf9fea0c8a57619bbf5513118db))
* **viz:** carry the 3D depth cue on the moving head instead of path beads ([76cd317](https://github.com/CoreySpohn/orbix/commit/76cd31718de55f4b99912f5579cf6e6059925d18))
* **viz:** default 3D orbits to text-color dots over dashed gray paths ([9961964](https://github.com/CoreySpohn/orbix/commit/99619645383cdd08e1b555f3387a5275d8bde646))
* **viz:** default a single-axis camera sweep and soften the depth-size swing ([4db9277](https://github.com/CoreySpohn/orbix/commit/4db9277bdb8a4477603f3c6313cfad391823e705))
* **viz:** encode planet radii in marker sizes via size_by_radius and per-track base_ms ([2ab19c3](https://github.com/CoreySpohn/orbix/commit/2ab19c320908c7354fbb82ab381cbd6a74ebf605))
* **viz:** make the head depth-cue helpers public ([05c442f](https://github.com/CoreySpohn/orbix/commit/05c442f874d17aa92eddafc6b0348735c46739a0))
* **viz:** match the 3D pane color to the axes facecolor ([ee5e4d4](https://github.com/CoreySpohn/orbix/commit/ee5e4d48df65b3f6b95222dae8eecf4235cd460a))


### Bug Fixes

* **docs:** call size_by_radius vectorized so the gallery builds on a clean env ([6f3437b](https://github.com/CoreySpohn/orbix/commit/6f3437bd279b48d0f13e1156d41d0ae2e00b66d3))
* **viz:** restore the hand-tuned near-side swell for the depth cue ([40ad1bc](https://github.com/CoreySpohn/orbix/commit/40ad1bc94dcda92460fca4a9de673a5a6f3c629d))
* **viz:** shrink the default head marker to the standard base size ([5ebc01e](https://github.com/CoreySpohn/orbix/commit/5ebc01e85569805e7368ff8e0843e4a45929fa36))
* **viz:** sweep the auto camera about the orbit normal so the drawn size holds ([2f9812e](https://github.com/CoreySpohn/orbix/commit/2f9812e2aee0ce72b4ab277d674ec7531510f65c))

## [1.0.0](https://github.com/CoreySpohn/orbix/compare/v0.9.0...v1.0.0) (2026-07-20)


### ⚠ BREAKING CHANGES

* drop utils (quasi_random -> photomancy)
* **observatory:** drop zodiacal photometry; geometry only (zodi -> skyscapes)
* remove system (Planets/Star/System) and exosims integration; owners: exosims-plugins, skyscapes
* promote orbit to orbix.orbit, solar_system to observatory; top-level exports
* **orbit:** recompute AB per call, arctan2 phase angle, shape-validated elements
* remove broken predict.pdet, discrete_e factory, dead bilinear path

### Features

* **equations:** elliptic multi-rev Lambert boundary-value solver ([24dfe46](https://github.com/CoreySpohn/orbix/commit/24dfe462df629e8bdde768a07fdc8539ef98e4fc))


### Bug Fixes

* **ci:** fix python floor mismatch with hwoutils and drop stale test job ([a181ade](https://github.com/CoreySpohn/orbix/commit/a181ade36e5036dab34858cc83f9cf5e913944bd))
* **ci:** modernize test workflow and fix python floor mismatch with hwoutils ([4186f0c](https://github.com/CoreySpohn/orbix/commit/4186f0c8e20a52225716db9e97fac5fd4398770c))
* **equations:** NaN-safe gradients in state_vector_to_keplerian at circular/equatorial ([32161b6](https://github.com/CoreySpohn/orbix/commit/32161b60ec878fbded18a1b4ce160987559417a3))
* **kepler:** append top e row to bilinear grids; ValueError on E=trig=False ([0126374](https://github.com/CoreySpohn/orbix/commit/012637406a1057c187e010a5546d0fa7cf6aefbc))
* **kepler:** correct cosE reconstruction at bit-exact M=pi ([92d3395](https://github.com/CoreySpohn/orbix/commit/92d33952dee081f5174d467d6f2a62b9147cb530))
* **kepler:** hermite 2pi seam unwrap, nearest-node lookups, honest linear-grid docs ([b7d6f21](https://github.com/CoreySpohn/orbix/commit/b7d6f21f55e723739b8f6ade03c14d40a4f478e5))
* **kepler:** wrap M mod 2pi in all shortcut solvers; document e domain ([0b2ede2](https://github.com/CoreySpohn/orbix/commit/0b2ede2acbdc506d53af3a24a43ec9222b4ab200))
* **orbit:** recompute AB per call, arctan2 phase angle, shape-validated elements ([c2a268f](https://github.com/CoreySpohn/orbix/commit/c2a268fb7ed7e1bfbbaf8f6218b5a63d5439814a))


### Code Refactoring

* drop utils (quasi_random -&gt; photomancy) ([86bd9e2](https://github.com/CoreySpohn/orbix/commit/86bd9e2228128ea8817bf7f9dff057a71473b9f8))
* **observatory:** drop zodiacal photometry; geometry only (zodi -&gt; skyscapes) ([3aa845d](https://github.com/CoreySpohn/orbix/commit/3aa845da230c1a8a44d27e56d2aae40a719e8f56))
* promote orbit to orbix.orbit, solar_system to observatory; top-level exports ([74f1c0c](https://github.com/CoreySpohn/orbix/commit/74f1c0cdee4357154dcf83205b14b57118b6a6d4))
* remove broken predict.pdet, discrete_e factory, dead bilinear path ([3a9ac12](https://github.com/CoreySpohn/orbix/commit/3a9ac1243e5c610e6ee1068b1731281da7f49792))
* remove system (Planets/Star/System) and exosims integration; owners: exosims-plugins, skyscapes ([0db3197](https://github.com/CoreySpohn/orbix/commit/0db31976f9a554f1b92a4b4239a050d3d99907fe))

## [0.9.0](https://github.com/CoreySpohn/orbix/compare/v0.8.0...v0.9.0) (2026-06-23)


### Miscellaneous Chores

* release 0.9.0 ([7b0cb77](https://github.com/CoreySpohn/orbix/commit/7b0cb77d555320b759f7128849a9504a1b509be9))

## [0.8.0](https://github.com/CoreySpohn/orbix/compare/v0.7.0...v0.8.0) (2026-06-23)


### Features

* Add Zenodo info ([b191fb7](https://github.com/CoreySpohn/orbix/commit/b191fb775f468c9c47eeb2a0794d7ce472fb4c2c))

## [0.7.0](https://github.com/CoreySpohn/orbix/compare/v0.6.0...v0.7.0) (2026-06-18)


### Features

* **fitting:** add Bayesian orbit-fitting module and numpyro extra ([09ea14e](https://github.com/CoreySpohn/orbix/commit/09ea14e0bea089be4e9200e3b42034480f123da4))
* **fitting:** add chunked fused batch eval and mixture proposal ([593c372](https://github.com/CoreySpohn/orbix/commit/593c372c30ea374c9e0ec1a3fc836e3561141c1e))
* **fitting:** add grid_search driver (two-stage AIS) ([5f1a930](https://github.com/CoreySpohn/orbix/commit/5f1a930c0175c9e3df6c58574c6c6fdb1fb28ce5))
* **fitting:** add grid-laydown seam with Roberts stage-1 fill ([585f312](https://github.com/CoreySpohn/orbix/commit/585f312169a582651ed333718feea5e26398200a))
* **fitting:** add masked observable evaluator (astrometry) ([4adf051](https://github.com/CoreySpohn/orbix/commit/4adf051013b3471630c9e81c9d615066d62721c8))
* **fitting:** add ParamBounds for grid-search ([45b628d](https://github.com/CoreySpohn/orbix/commit/45b628dca5b96da44a098e90c0499fa0030a3f1f))
* **fitting:** add ParticlePosterior with SIR sampling ([9e76a0b](https://github.com/CoreySpohn/orbix/commit/9e76a0b23f191317756c39a9c449cc7a9bdbf02c))
* **fitting:** add shape-parameterization seam with EccVectorShape ([2dde43a](https://github.com/CoreySpohn/orbix/commit/2dde43a7682be6477535483283394d06a1296279))
* **fitting:** export grid-search public API ([fa25941](https://github.com/CoreySpohn/orbix/commit/fa2594117f1147f02fa3728cc5ef6a6c75b370f4))
* **fitting:** vendor pure-JAX Roberts quasi-random sequence ([27a0cf8](https://github.com/CoreySpohn/orbix/commit/27a0cf8a276d31f9fd732d57991c0c55dfacf7da))


### Bug Fixes

* **fitting:** guard grid-search chunk/survivor inputs and bounds ordering ([27ebd97](https://github.com/CoreySpohn/orbix/commit/27ebd978f0d26cf365af33c9a37f5397a6c26c09))
* **fitting:** inverse-CDF resampling in ParticlePosterior.sample (avoid O(n*samples) memory) ([0871c04](https://github.com/CoreySpohn/orbix/commit/0871c046bd35fdd44f62cca001cfb9451e1fb3e3))
* **fitting:** make find_init Kepler-consistent (rank by period_to_sma-constrained residual) ([b15640d](https://github.com/CoreySpohn/orbix/commit/b15640dda046174797be2412ba77a35c8b0324b6))

## [0.6.0](https://github.com/CoreySpohn/orbix/compare/v0.5.1...v0.6.0) (2026-05-22)


### Features

* Adding repr ([606c147](https://github.com/CoreySpohn/orbix/commit/606c147a20db836b00c39d057a4b3e1e9c6817be))

## [0.5.1](https://github.com/CoreySpohn/orbix/compare/v0.5.0...v0.5.1) (2026-05-18)


### Bug Fixes

* Renaming and updating docstrings to be less confusing on angle conventions ([231de10](https://github.com/CoreySpohn/orbix/commit/231de10e8fbc30700183c95412cc727721228bbc))

## [0.5.0](https://github.com/CoreySpohn/orbix/compare/v0.4.0...v0.5.0) (2026-04-23)


### Features

* **equations:** port state_vector_to_keplerian from orbit-fitting ([13ddcdc](https://github.com/CoreySpohn/orbix/commit/13ddcdc3018bfa6354b8590af61639a70e2c0831))
* **observatory:** add Observatory composition wrapper ([4f9c72a](https://github.com/CoreySpohn/orbix/commit/4f9c72a37b8d60f3d79f8ad6274a9fac3242152f))
* **orbit:** KeplerianOrbit with cached AB matrices ([0ab29e0](https://github.com/CoreySpohn/orbix/commit/0ab29e0f99d527067d5b72066c6eee01b9d07d36))
* **orbit:** KeplerianOrbit.propagate returns (r_AU, phase_angle_rad, dist_AU) ([c72986b](https://github.com/CoreySpohn/orbix/commit/c72986bbba712404b2262c46b9fe53f7eb8030c4))
* **orbit:** position_arcsec and separation_arcsec fast paths ([69d27a4](https://github.com/CoreySpohn/orbix/commit/69d27a49e4e63a020962e7846d78b5b3b93b3c09))
* **orbit:** scaffold AbstractOrbit module ([28bb767](https://github.com/CoreySpohn/orbix/commit/28bb767591dfd4ecb71d6b536b0bbf396ef4824f))


### Bug Fixes

* **orbit:** import constants from hwoutils per migration plan ([d53582c](https://github.com/CoreySpohn/orbix/commit/d53582cbe5aeb3e4346f0c5efb620947c9d6e4c5))
* **planets:** convert K_mps from AU/d to m/s ([6ef2bd0](https://github.com/CoreySpohn/orbix/commit/6ef2bd0417a8696b39ba4584393758faed065368))
* **planets:** import constants from hwoutils per migration plan ([86e8660](https://github.com/CoreySpohn/orbix/commit/86e8660c723cc3022da1ff21cf82d9129bfe74b7))

## [0.4.0](https://github.com/CoreySpohn/orbix/compare/v0.3.0...v0.4.0) (2026-02-09)


### Features

* Adding observatory halo orbit and zodiacal light functions ([d853b5d](https://github.com/CoreySpohn/orbix/commit/d853b5d34a5ae4b2a3ecd148f4af8687881fbedc))

## [0.3.0](https://github.com/CoreySpohn/orbix/compare/v0.2.0...v0.3.0) (2025-12-20)


### Features

* Adding overhead time as an optional component of the dMag0 values. Fixing alpha log spacing issue ([2c0aeb8](https://github.com/CoreySpohn/orbix/commit/2c0aeb858cfd10fdcdd29ed678efe6d683a05603))

## [0.2.0](https://github.com/CoreySpohn/orbix/compare/v0.1.0...v0.2.0) (2025-11-20)


### Features

* Add solve_trig function for computing just sine and cosine of eccentric anomaly ([e7388c4](https://github.com/CoreySpohn/orbix/commit/e7388c413d5f8f95f0ace14df915c3c2f029a464))


### Bug Fixes

* update trig_solver field to static in System class ([24be3f0](https://github.com/CoreySpohn/orbix/commit/24be3f05723f1a62f4044f2de1fb921085b8b1e7))

## [0.1.0](https://github.com/CoreySpohn/orbix/compare/v0.0.2...v0.1.0) (2025-10-07)


### Features

* Add a position function that operates on a single orbit/position ([1e088d9](https://github.com/CoreySpohn/orbix/commit/1e088d9821c68012b577961aceb8955be30fe5d9))
* Add jit-compilation to the Planet class ([d0aac5e](https://github.com/CoreySpohn/orbix/commit/d0aac5e8f3c1269dbfb3957dfa57e030d3aa4bf6))
* Add Lambert phase function and polynomial approximation ([fe808d7](https://github.com/CoreySpohn/orbix/commit/fe808d7c8507f321292e8d06ac6e0b4c2af37d58))
* Add orbital mechanics equations ([84992df](https://github.com/CoreySpohn/orbix/commit/84992df3cefab98c78161574b334d36e473e939b))
* Add pos/velocity vector calculations and rework jits in Planet ([032064a](https://github.com/CoreySpohn/orbix/commit/032064ab99ab7ed65e8cd49a310cbc2ddc9ad693))
* Adding basic constants ([0c5c1cc](https://github.com/CoreySpohn/orbix/commit/0c5c1ccd015d422cb939714c767ed373af4f1a44))
* Adding initial planet/system/star objects ([38c7209](https://github.com/CoreySpohn/orbix/commit/38c72098ed2ce304fc2aceb33f549ce68afdd255))
* Basic propagation ([8ddad40](https://github.com/CoreySpohn/orbix/commit/8ddad409daa6b0988dba5c7411af281f7dcc8f35))
* Calculate probability of detection for EXOSIMS ([c9225f8](https://github.com/CoreySpohn/orbix/commit/c9225f8594f46fedf37b7bca20ee7709ef9bab9c))
* Fully grid based eccentric anomaly calculations with new fitting grids for joint RV/astrometric data ([c259fee](https://github.com/CoreySpohn/orbix/commit/c259fee3fb249005ffc32e5b9d29e6467fa03db3))
* Indexing improvement to bilinear E grid solver, add `get_grid_solver` function to easily select from the available ones ([d0781bc](https://github.com/CoreySpohn/orbix/commit/d0781bc4c2ffe772d929cd556ecb1cffec49b197))
* Introduce Planets class and update system structure ([bb7e467](https://github.com/CoreySpohn/orbix/commit/bb7e4679cd91c5978f9ee9ffc4d561f343bfbad3))
* Refactor Lambert phase function ([6e89e59](https://github.com/CoreySpohn/orbix/commit/6e89e59438b1f7dd328fb61683b6910d0d4f0dc2))
* Update to kEZ formulation ([8413e27](https://github.com/CoreySpohn/orbix/commit/8413e279b3495726b2674c91dcd4ce272a636dc6))

## [0.0.2](https://github.com/CoreySpohn/orbix/compare/v0.0.1...v0.0.2) (2024-11-02)


### Bug Fixes

* Removing unnecessary jits ([ce37254](https://github.com/CoreySpohn/orbix/commit/ce3725419a5b948e5b9a3ce670fbe9f1468d301e))

## 0.0.1 (2024-11-02)


### Features

* Add eccentric anomaly solver ([cf44bb0](https://github.com/CoreySpohn/orbix/commit/cf44bb0133759fc5542861c769eace9457f8a3d7))


### Miscellaneous Chores

* release 0.0.1 ([d5626e9](https://github.com/CoreySpohn/orbix/commit/d5626e903416ba00d737a6ead04c13d3d1ccb844))
