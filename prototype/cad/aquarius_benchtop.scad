// ============================================================================
// Aquarius Benchtop Prototype — Parametric Split-Stack CAD (OpenSCAD)
// ============================================================================
// Geometry derived directly from Theorems A1-A4, A9, A10, A12, and A13 of:
//   Aquarius: Exact Reading and Writing in a Closed Circulation
//
// Chosen optimal design point (perfected via axisymmetric & 3D GPU CFD at Re_R=3500):
//   R_eff    = 15.00 mm   (inviscid Prandtl-Batchelor core radius)
//   d_comp   = +0.32 mm   (equatorial no-slip boundary-layer displacement compensation at Re_R=3500)
//   R_cut    = 15.32 mm   (milled equatorial semi-axis; places real r*_sim at 10.614 mm axisym / 10.694 mm 3D GPU)
//   gamma_ar =  2.00      (aspect ratio H/R; K = 936.50, K_NS = 980.61, S = 7.3715, Q_g = -127.04, D = 23.51)
//   H_cut    = 30.64 mm   (milled polar semi-axis; full cavity height 2H = 61.28 mm)
//   c_shell  =  0.10      (measured stream surface Psi = 0.10; d_wall = 1.191 mm = 1.09 * delta_99_3d, inside r_peak_3d)
//   Drive    =  2.0 kHz Quadrupole AC Lorentz (4x 46.8 deg c6-nulled flush RuO2-Ti wall electrodes +
//               4x external laminated MnZn 3C90 ferrite quadrupole poles at 45/135/225/315 deg, B_wall=75 mT)
//   Thermal  =  Upper 22 mm sapphire optical/thermal pole window + lower coaxial TEC1-12706 cold plate
//   Stack    = 240.0 mm OD x 80.0 mm total height (two 40.0 mm cast PMMA slabs)
// ============================================================================

$fn = 96;

// --- Render Mode Selector ---
// "lower_plate" : CNC lower half-stack (z in [-plate_half_thk, 0])
// "upper_plate" : CNC upper optical half-stack (z in [0, +plate_half_thk])
// "exploded"    : Both half-plates separated vertically with fasteners & O-rings shown
// "assembly"    : Closed 80 mm split stack
// "section"     : Half-cutaway through z-r meridional plane for internal inspection
RENDER_MODE = "exploded";
EXPLODE_GAP = 28.0;

// --- 1. Derived Ellipsoidal Cavity & Shell Parameters (mm) ---
R_eff       = 15.00;                         // Target inviscid core equatorial radius R
delta_comp  = 0.32;                          // No-slip BL displacement compensation (+0.32 mm at Re_R=3500)
R_cav       = R_eff + delta_comp;            // Milled cavity equatorial semi-axis R_cut = 15.32 mm
gamma_ar    = 2.00;                          // Aspect ratio H / R
H_cav       = R_cav * gamma_ar;              // Milled cavity polar semi-height H_cut = 30.64 mm
c_shell     = 0.10;                          // Stream-function level Psi = c (outermost 3D-clear optimum)
a_shell     = sqrt(0.25 - c_shell);          // Circle radius a = 0.387298

// Exact Theorem A2/A4 & Theorem A12 midplane radii on the compensated inviscid core R_eff = 15.00 mm (z = 0)
r_star      = R_eff / sqrt(2);               // 10.6066 mm (axisym 10.614 mm; 3D GPU 10.694 mm)
r_shell_in  = R_eff * sqrt(0.5 - a_shell);   //  5.0357 mm (inner rising crossing of Psi = 0.10)
r_shell_out = R_eff * sqrt(0.5 + a_shell);   // 14.1295 mm (outer returning crossing; d_wall = 1.191 mm = 1.09*d99_3d)
z_shell_max = (R_eff * gamma_ar) * sqrt(1 - 2 * sqrt(c_shell)); // 18.1876 mm (axial apex of Psi = 0.10)

// --- 2. D12 Ring, Coupling Channel, & Cast PMMA Stack (mm) ---
N_cells        = 12;                         // Dihedral D12 ring (Theorem A9)
R_ring         = 90.00;                      // Cavity pitch radius (chord = 46.59 mm, web = 15.95 mm)
d_chan         = 3.00;                       // Corner-free toroidal coupling channel diameter (CFD-tuned)
R_outer        = 120.00;                     // Outer plate radius (240.0 mm OD)
plate_half_thk = 40.00;                      // Standard 40.0 mm cast PMMA slab per half (80.0 mm stack)
plate_floor    = plate_half_thk - H_cav;     // 9.36 mm solid PMMA roof/floor above cavity apex

// --- 3. Volume-Matched K = 0 Constant-Inertia Null Cylinder (Theorem A12(e)) ---
// V_ell = (4/3)*pi*R^2*H = pi*R_ref^2*(2*H) => R_ref = R * sqrt(2/3)
R_ref_cyl      = R_cav * sqrt(2 / 3);        // 12.5087 mm
r_star_null    = r_star * sqrt(2 / 3);       //  8.6603 mm
r_out_null     = r_shell_out * sqrt(2 / 3);  // 11.5367 mm
r_in_null      = r_shell_in * sqrt(2 / 3);   //  4.1116 mm

// --- 4. Sensor Ports, Magnet Seats, Seals, & Fasteners (mm) ---
d_port_bore    = 1.00;                       // Precision 1.0 mm sensor / capillary sleeve through-bore
d_port_cbore   = 3.20;                       // M3 / 1/16" capillary ferrule & O-ring counterbore
h_port_cbore   = 5.00;                       // Counterbore depth from outer face

// Local azimuths inside each cell (0 deg = radially outward; +/-90 deg = coupling torus)
ang_rstar      = 0.0;                        // r_* midplane pressure tap
ang_shell_out  = 35.0;                       // Psi = 0.10 outer shell port (8.18 mm center-to-center from r_* tap)
ang_shell_in   = 180.0;                      // Psi = 0.10 inner shell port (15.64 mm from r_* tap)

// Coaxial N52 NdFeB ring-magnet counterbore pockets on outer faces (Gate G3 thermomagnetic mode)
// Annular seat sits strictly outside the sensor-port envelope (r_out + 1.60 = 15.73 mm < 16.25 mm)
// leaving the full 32.5 mm central aperture optically clear for PIV / optical encoders.
d_mag_od       = 40.50;                      // Active cell N52 ring magnet outer diameter (r = 20.25 mm)
d_mag_id       = 32.50;                      // Active cell N52 ring magnet inner diameter (r = 16.25 mm)
d_mag_null_od  = 35.50;                      // Null cylinder matched magnet outer diameter (r = 17.75 mm)
d_mag_null_id  = 27.50;                      // Null cylinder matched magnet inner diameter (r = 13.75 mm)
h_mag_pocket   = 5.00;                       // Magnet recess depth into 9.36 mm floor/roof

// Quadrupole AC Lorentz Drive Hardware (Re_R = 3500 in 1.5 M MnCl2, f_AC = 2.0 kHz, B_wall = 75 mT)
// 4 flush curved RuO2-Ti wall electrode pockets at 0, 90, 180, 270 deg (c6-nulled arc = 46.8 deg, +/-23.4 deg)
// strictly clear of the +35 deg shell sensor port (2.60 mm arc web)
elec_arc_deg   = 46.8;                       // Exact c6-nulling electrode arc width (strip_frac = 0.52)
elec_recess_r  = 0.20;                       // Flush 0.20 mm RuO2-Ti foil wall recess
elec_z_half    = 24.00;                      // Axial electrode coverage |z| <= 24.0 mm
// 4 external MnZn 3C90 ferrite quadrupole pole-shoe pockets at 45, 135, 225, 315 deg
// Blind from outer faces to z = +/-2.0 mm (keeps z = 0 Viton O-ring sealing plane 100% solid PMMA)
r_pole_in      = 17.20;                      // Inner pole face radius (1.88 mm PMMA wall from R_cut = 15.32 mm)
r_pole_out     = 20.20;                      // Outer pole shoe radius (1.19 mm clear inside R_seal_out = 109 mm)
w_pole_shoe    = 6.00;                       // Tangential pole shoe width (6.41 mm clear of neighbor cell poles)
z_pole_gap     = 2.00;                       // Solid PMMA sealing land above/below z = 0 mating plane
// Upper-plate sapphire thermal-optical pole window (1.5 mm sapphire disk coupled to TEC1-12706 cold plate)
d_sapphire_win = 22.00;                      // Optical/thermal window OD (1.53 mm clear of r_out counterbore)
h_sapphire_pkt = 7.50;                       // Recess depth from z = +40 mm (leaves 1.86 mm PMMA roof to apex)

// Viton O-ring face-seal grooves on lower plate z = 0 mating surface (2.5 mm wide x 1.8 mm deep)
w_oring        = 2.50;
h_oring        = 1.80;
R_seal_out     = 109.00;                     // Outside cavity rim (105.32 mm), inside outer bolts (114 mm)
R_seal_in      = 68.00;                      // Inside cavity rim (74.68 mm), outside inner bolts (60 mm)
R_seal_null    = 16.50;                      // Outside null cylinder (12.51 mm), inside null bolts (24 mm)

// Non-magnetic 316SS / Ti M4 fasteners & alignment dowels
d_m4_clear     = 4.30;                       // M4 clearance bore
d_m4_cbore     = 7.60;                       // M4 SHCS head / nut pocket
h_m4_cbore     = 4.50;
R_bolt_out     = 114.00;                     // 12 outer bolts (clocked between cells at (i+0.5)*30 deg)
R_bolt_in      = 60.00;                      // 12 inner bolts
R_bolt_null    = 24.00;                      // 6 bolts clamping the central K = 0 null cylinder
R_dowel        = 42.00;                      // 3 asymmetric Ø4.0 mm alignment dowels
d_dowel        = 4.00;
dowel_angles   = [15.0, 135.0, 240.0];

// Gate G2 Triodos 3-Branch Carry-Trit Test Junction (Theorem A10 & A13)
// Placed cleanly at R = 42 mm, angle = 300 deg (clear of dowels, bolts, and seals)
R_triodos      = 42.00;
ang_triodos    = 300.0;
L_tri_branch   = 11.00;                      // Equal conductance branch length (3 x 120 deg)
d_tri_chan     = 2.00;                       // Branch channel diameter (semicircular groove per half)
d_tri_node     = 3.00;                       // Central triodos junction well diameter
d_tri_coil     = 12.00;                      // Upper-plate Kelvin bias coil seat diameter

// --- Verification Echoes ---
echo(str("Aquarius Design Point: R=", R_cav, "mm, gamma=", gamma_ar, ", H=", H_cav, "mm, stack=", 2*plate_half_thk, "mm"));
echo(str("Shell c=", c_shell, ": r_in=", r_shell_in, "mm, r*=", r_star, "mm, r_out=", r_shell_out, "mm, d_eq=", R_cav - r_shell_out, "mm"));
echo(str("Null K=0 Cylinder: R_ref=", R_ref_cyl, "mm, height=", 2*H_cav, "mm"));


// ============================================================================
// Primitive Geometry Modules
// ============================================================================

module ellipsoid_cavity() {
    scale([R_cav, R_cav, H_cav])
        sphere(r = 1.0);
}

module null_control_cylinder() {
    cylinder(h = 2 * H_cav, r = R_ref_cyl, center = true);
}

module d12_coupling_torus() {
    rotate_extrude(angle = 360)
        translate([R_ring, 0, 0])
            circle(d = d_chan);
}

module oring_groove(r_seal) {
    translate([0, 0, -h_oring])
        rotate_extrude(angle = 360)
            translate([r_seal - w_oring / 2, 0, 0])
                square([w_oring, h_oring + 0.1]);
}

// Vertical sensor port entering from z = -plate_half_thk up to z = 0 (opens into lower cavity wall)
module lower_sensor_port(r_loc, ang_loc) {
    rotate([0, 0, ang_loc])
        translate([r_loc, 0, 0]) {
            // Precision through-bore from outer bottom face to cavity interior
            translate([0, 0, -plate_half_thk - 0.5])
                cylinder(h = plate_half_thk + 0.5, d = d_port_bore);
            // Outer ferrule / O-ring gland counterbore
            translate([0, 0, -plate_half_thk - 0.5])
                cylinder(h = h_port_cbore + 0.5, d = d_port_cbore);
        }
}

// Upper-plate optical encoder collimation & alignment micro-dimple over chosen shell
module upper_shell_optical_port(r_loc, ang_loc) {
    rotate([0, 0, ang_loc])
        translate([r_loc, 0, plate_half_thk - h_port_cbore])
            cylinder(h = h_port_cbore + 0.5, d = d_port_cbore);
}

// Coaxial annular magnet seat on outer face (lower: z_sign = -1, upper: z_sign = +1)
module coaxial_magnet_pocket(z_sign, d_od = d_mag_od, d_id = d_mag_id) {
    z_start = (z_sign < 0) ? (-plate_half_thk - 0.5) : (plate_half_thk - h_mag_pocket);
    translate([0, 0, z_start])
        difference() {
            cylinder(h = h_mag_pocket + 0.5, d = d_od);
            translate([0, 0, -0.5])
                cylinder(h = h_mag_pocket + 1.5, d = d_id);
        }
}

// 4 external MnZn 3C90 ferrite AC quadrupole pole-shoe pockets (at 45, 135, 225, 315 deg)
// Entering vertically from outer face down to z = +/-z_pole_gap so z = 0 seal land stays solid
module quadrupole_ac_pole_pockets(z_sign) {
    h_slot = plate_half_thk - z_pole_gap + 0.5;
    z_start = (z_sign < 0) ? (-plate_half_thk - 0.5) : z_pole_gap;
    r_mid = 0.5 * (r_pole_in + r_pole_out);
    t_rad = r_pole_out - r_pole_in;
    for (ang_p = [45.0, 135.0, 225.0, 315.0]) {
        rotate([0, 0, ang_p])
            translate([r_mid, 0, z_start + 0.5 * h_slot])
                cube([t_rad, w_pole_shoe, h_slot], center = true);
    }
}

// 4 flush curved RuO2-Ti wall electrode pockets (0, 90, 180, 270 deg, +/-23.4 deg)
module quadrupole_electrode_recesses() {
    intersection() {
        scale([R_cav + elec_recess_r, R_cav + elec_recess_r, H_cav + elec_recess_r])
            sphere(r = 1.0);
        union() {
            for (ang_e = [0.0, 90.0, 180.0, 270.0]) {
                rotate([0, 0, ang_e - 0.5 * elec_arc_deg])
                    rotate_extrude(angle = elec_arc_deg)
                        translate([0, -elec_z_half, 0])
                            square([R_cav + 2.0, 2.0 * elec_z_half]);
            }
        }
    }
}

// Upper-plate sapphire thermal-optical pole window recess (for TEC1-12706 cooling + PIV optics)
module upper_sapphire_window_pocket() {
    translate([0, 0, plate_half_thk - h_sapphire_pkt])
        cylinder(h = h_sapphire_pkt + 0.5, d = d_sapphire_win);
}

// M4 fastener hole with counterbore on outer face
module m4_fastener_bore(r_bolt, ang_bolt, z_sign) {
    rotate([0, 0, ang_bolt])
        translate([r_bolt, 0, 0]) {
            z_base = (z_sign < 0) ? (-plate_half_thk - 0.5) : -0.5;
            translate([0, 0, z_base])
                cylinder(h = plate_half_thk + 1.0, d = d_m4_clear);
            z_cb = (z_sign < 0) ? (-plate_half_thk - 0.5) : (plate_half_thk - h_m4_cbore);
            translate([0, 0, z_cb])
                cylinder(h = h_m4_cbore + 0.5, d = d_m4_cbore);
        }
}

// Alignment dowel blind hole (10 mm deep into each mating face at z = 0)
module alignment_dowel_hole(z_sign) {
    for (ang = dowel_angles) {
        rotate([0, 0, ang])
            translate([R_dowel, 0, (z_sign < 0) ? -10.0 : -0.1])
                cylinder(h = 10.1, d = d_dowel);
    }
}

// Gate G2 Triodos 3-branch equal-conductance junction (Theorem A10 & A13)
module triodos_junction_cutout(is_lower) {
    rotate([0, 0, ang_triodos])
        translate([R_triodos, 0, 0]) {
            // Central triodos junction well on split plane
            sphere(d = d_tri_node);
            // Three symmetric 120-degree equal-conductance channels (a, b, reference)
            for (k = [0 : 2]) {
                rotate([0, 0, k * 120]) {
                    rotate([0, 90, 0])
                        cylinder(h = L_tri_branch, d = d_tri_chan);
                    // Vertical inlet/reference port at branch end (in lower plate)
                    if (is_lower) {
                        translate([L_tri_branch, 0, -plate_half_thk - 0.5])
                            cylinder(h = plate_half_thk + 0.5, d = d_port_bore);
                        translate([L_tri_branch, 0, -plate_half_thk - 0.5])
                            cylinder(h = h_port_cbore + 0.5, d = d_port_cbore);
                    }
                }
            }
            // Central junction readout tap (lower plate) & Kelvin bias coil seat (upper plate)
            if (is_lower) {
                translate([0, 0, -plate_half_thk - 0.5])
                    cylinder(h = plate_half_thk + 0.5, d = d_port_bore);
                translate([0, 0, -plate_half_thk - 0.5])
                    cylinder(h = h_port_cbore + 0.5, d = d_port_cbore);
                // Dedicated O-ring groove isolating the triodos junction
                oring_groove(L_tri_branch + 4.5);
            } else {
                translate([0, 0, plate_half_thk - 8.0])
                    cylinder(h = 8.5, d = d_tri_coil);
            }
        }
}


// ============================================================================
// CNC Plate Modules
// ============================================================================

module aquarius_lower_plate() {
    difference() {
        // Monolithic 40 mm cast PMMA lower half-plate (z in [-40, 0])
        translate([0, 0, -plate_half_thk])
            cylinder(h = plate_half_thk, r = R_outer);

        // 12 Prolate Ellipsoidal Cavities (gamma = 2.0) + r_* & Psi=0.10 shell ports + AC Lorentz pockets
        for (i = [0 : N_cells - 1]) {
            ang = i * (360 / N_cells);
            rotate([0, 0, ang])
                translate([R_ring, 0, 0]) {
                    ellipsoid_cavity();
                    quadrupole_electrode_recesses();
                    quadrupole_ac_pole_pockets(-1);
                    lower_sensor_port(r_star, ang_rstar);
                    lower_sensor_port(r_shell_out, ang_shell_out);
                    lower_sensor_port(r_shell_in, ang_shell_in);
                    coaxial_magnet_pocket(-1);
                }
        }

        // Corner-free D12 toroidal coupling channel
        d12_coupling_torus();

        // Central K = 0 Volume-Matched Constant-Inertia Null Cylinder + matched ports
        null_control_cylinder();
        lower_sensor_port(r_star_null, ang_rstar);
        lower_sensor_port(r_out_null, ang_shell_out);
        lower_sensor_port(r_in_null, ang_shell_in);
        coaxial_magnet_pocket(-1, d_mag_null_od, d_mag_null_id);

        // Gate G2 Triodos 3-Branch Carry-Trit Test Junction
        triodos_junction_cutout(true);

        // Viton O-ring face-seal grooves on z = 0 mating plane
        oring_groove(R_seal_out);
        oring_groove(R_seal_in);
        oring_groove(R_seal_null);

        // 30 Non-magnetic M4 fastener bores (12 outer + 12 inner + 6 null-cylinder)
        for (i = [0 : N_cells - 1]) {
            ang_b = (i + 0.5) * (360 / N_cells);
            m4_fastener_bore(R_bolt_out, ang_b, -1);
            m4_fastener_bore(R_bolt_in, ang_b, -1);
        }
        for (j = [0 : 5]) {
            m4_fastener_bore(R_bolt_null, j * 60.0 + 30.0, -1);
        }

        // 3 Asymmetric alignment dowel sockets
        alignment_dowel_hole(-1);
    }
}

module aquarius_upper_plate() {
    difference() {
        // Monolithic 40 mm cast PMMA upper optical half-plate (z in [0, +40])
        cylinder(h = plate_half_thk, r = R_outer);

        // 12 Prolate Ellipsoidal Upper Halves + sapphire thermal/optical window + AC quadrupole poles
        for (i = [0 : N_cells - 1]) {
            ang = i * (360 / N_cells);
            rotate([0, 0, ang])
                translate([R_ring, 0, 0]) {
                    ellipsoid_cavity();
                    quadrupole_electrode_recesses();
                    quadrupole_ac_pole_pockets(+1);
                    upper_sapphire_window_pocket();
                    // Optical Vernier/quadrature encoder alignment pockets over chosen shell
                    upper_shell_optical_port(r_shell_out, ang_shell_out);
                    coaxial_magnet_pocket(+1);
                }
        }

        // Corner-free D12 toroidal coupling channel (upper semicircle)
        d12_coupling_torus();

        // Central K = 0 Volume-Matched Null Cylinder (upper half) + optical seat
        null_control_cylinder();
        upper_shell_optical_port(r_out_null, ang_shell_out);
        coaxial_magnet_pocket(+1, d_mag_null_od, d_mag_null_id);

        // Gate G2 Triodos upper channel half & Kelvin bias coil recess
        triodos_junction_cutout(false);

        // 30 Non-magnetic M4 fastener bores
        for (i = [0 : N_cells - 1]) {
            ang_b = (i + 0.5) * (360 / N_cells);
            m4_fastener_bore(R_bolt_out, ang_b, +1);
            m4_fastener_bore(R_bolt_in, ang_b, +1);
        }
        for (j = [0 : 5]) {
            m4_fastener_bore(R_bolt_null, j * 60.0 + 30.0, +1);
        }

        // 3 Asymmetric alignment dowel sockets
        alignment_dowel_hole(+1);
    }
}

module viton_orings_visual() {
    color([0.15, 0.15, 0.15]) {
        for (r_s = [R_seal_out, R_seal_in, R_seal_null]) {
            rotate_extrude(angle = 360)
                translate([r_s, 0, 0])
                    circle(d = 2.0);
        }
    }
}

module fasteners_visual() {
    color([0.75, 0.78, 0.82]) {
        for (i = [0 : N_cells - 1]) {
            ang_b = (i + 0.5) * (360 / N_cells);
            for (r_b = [R_bolt_out, R_bolt_in]) {
                rotate([0, 0, ang_b])
                    translate([r_b, 0, -plate_half_thk])
                        cylinder(h = 2 * plate_half_thk + 6, d = 3.9);
            }
        }
        for (j = [0 : 5]) {
            rotate([0, 0, j * 60.0 + 30.0])
                translate([R_bolt_null, 0, -plate_half_thk])
                    cylinder(h = 2 * plate_half_thk + 6, d = 3.9);
        }
    }
}


// ============================================================================
// Top-Level Dispatch
// ============================================================================

if (RENDER_MODE == "lower_plate") {
    aquarius_lower_plate();
} else if (RENDER_MODE == "upper_plate") {
    aquarius_upper_plate();
} else if (RENDER_MODE == "assembly") {
    color([0.82, 0.92, 0.98, 0.85]) aquarius_lower_plate();
    color([0.88, 0.96, 1.00, 0.55]) aquarius_upper_plate();
    viton_orings_visual();
    fasteners_visual();
} else if (RENDER_MODE == "exploded") {
    color([0.82, 0.92, 0.98, 0.90]) aquarius_lower_plate();
    translate([0, 0, EXPLODE_GAP / 2]) viton_orings_visual();
    translate([0, 0, EXPLODE_GAP]) color([0.88, 0.96, 1.00, 0.65]) aquarius_upper_plate();
} else if (RENDER_MODE == "section") {
    difference() {
        union() {
            color([0.82, 0.92, 0.98]) aquarius_lower_plate();
            color([0.88, 0.96, 1.00]) aquarius_upper_plate();
        }
        translate([-R_outer - 5, -R_outer - 5, -plate_half_thk - 5])
            cube([2 * R_outer + 10, R_outer + 5, 2 * plate_half_thk + 10]);
    }
}
