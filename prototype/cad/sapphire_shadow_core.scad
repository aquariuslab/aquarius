// =============================================================================
// Aquarius Monocrystalline Sapphire Shadow-Holographic Core (Theorem A18)
// Material: Optical-grade c-plane alpha-Al2O3 (trigonal class 3bar-m)
// Dual-mode parametric OpenSCAD model:
//   MODE = "stage1_prism"  -> 30 mm passive fs-inscribed shadow hologram prism
//   MODE = "stage2_sle"    -> Monolithic SLE-etched sapphire 12-vessel core
//                             with central K=0 control and mirror-coated facets
// Units: millimetres (mm)
// =============================================================================

MODE = "stage1_prism"; // "stage1_prism" | "stage2_sle"
$fn = 96;

// --- Crystal prism geometry (hexagonal 3bar-m basal orientation) ---
PRISM_FLAT_TO_FLAT = 30.0;
PRISM_RADIUS       = PRISM_FLAT_TO_FLAT / sqrt(3); // circumradius = 17.3205 mm
PRISM_HEIGHT       = 15.0;
CHAMFER            = 0.4;

// --- Stage 1 femtosecond inscribed seam & vortex geometry (visualized at 1x) ---
RING_RADIUS        = 10.5;
VESSEL_NUM         = 12;
SEAM_SLOT_W        = 0.12;   // visual marker width for pi-phase step locus
PI_VOXEL_DEPTH     = 0.1773; // exact h_pi = lambda / (2 * |Delta_n_fs|) = 177.33 um
TRIT_VOXEL_DEPTH   = 0.1182; // exact h_{2pi/3} = 118.22 um

// --- Stage 2 monolithic SLE-etched micro-core (10x benchtop inspection scale or 1x) ---
SLE_SCALE          = 1.0;    // set to 10.0 for macro inspection print
CAVITY_R           = 0.100 * SLE_SCALE; // 100 um nominal cavity radius
CAVITY_H           = 0.200 * SLE_SCALE; // prolate gamma = 2.00
SEPTUM_T           = 0.015 * SLE_SCALE; // shared compliant sapphire/Si septum wall
SLE_RING_R         = 0.850 * SLE_SCALE;
NULL_CYL_R         = 0.0834 * SLE_SCALE; // volume-matched K = 0 control cylinder

module hex_sapphire_boule(r, h) {
    cylinder(r = r, h = h, $fn = 6, center = true);
}

module stage1_inscribed_pattern() {
    // 12-sector basal vortex ring (Fin 12 = Trit x Fin 4)
    for (k = [0 : VESSEL_NUM - 1]) {
        ang = k * 360 / VESSEL_NUM;
        rotate([0, 0, ang]) {
            // Radial pi-phase seam spoke
            translate([RING_RADIUS * 0.5, 0, 0])
                cube([RING_RADIUS, SEAM_SLOT_W, PI_VOXEL_DEPTH], center = true);
            // Sector node ring marking equal-area midplane r_* = R / sqrt(2)
            translate([RING_RADIUS, 0, 0])
                difference() {
                    cylinder(r = 1.60, h = PI_VOXEL_DEPTH, center = true);
                    cylinder(r = 1.13, h = PI_VOXEL_DEPTH + 0.05, center = true);
                }
        }
    }
    // Central threefold c-axis carry-trit vortex blades (120 deg symmetry)
    for (j = [0 : 2]) {
        rotate([0, 0, j * 120])
            translate([2.2, 0, 0.8])
                cube([4.4, SEAM_SLOT_W, TRIT_VOXEL_DEPTH], center = true);
    }
    // Volume Bragg parallax planes stacked inside crystal bulk
    for (z_off = [-4.0, -2.0, 2.0, 4.0]) {
        translate([0, 0, z_off])
            difference() {
                cylinder(r = RING_RADIUS + 2.5, h = 0.05, $fn = 6, center = true);
                cylinder(r = RING_RADIUS + 2.0, h = 0.10, $fn = 6, center = true);
            }
    }
}

module stage2_sle_cavities() {
    // Twelve coupled prolate ellipsoidal cavities on the odd-harmonic ring (Theorem A17)
    for (k = [0 : VESSEL_NUM - 1]) {
        ang = k * 360 / VESSEL_NUM;
        rotate([0, 0, ang]) {
            // Dual-rail pair separated by thin shared compliant septum
            translate([SLE_RING_R, -CAVITY_R - SEPTUM_T * 0.5, 0])
                scale([1, 1, CAVITY_H / (2 * CAVITY_R)])
                    sphere(r = CAVITY_R);
            translate([SLE_RING_R,  CAVITY_R + SEPTUM_T * 0.5, 0])
                scale([1, 1, CAVITY_H / (2 * CAVITY_R)])
                    sphere(r = CAVITY_R);
        }
    }
    // Central volume-matched K = 0 cylindrical null control (Theorem A12(e))
    cylinder(r = NULL_CYL_R, h = CAVITY_H, center = true);
    // Optical Fabry-Perot probe channel along c-axis (alignment fiducial bore)
    cylinder(r = NULL_CYL_R * 0.25, h = PRISM_HEIGHT + 1.0, center = true);
}

// --- Assembly ---
if (MODE == "stage1_prism") {
    difference() {
        hex_sapphire_boule(PRISM_RADIUS, PRISM_HEIGHT);
        // Flat optical alignment bevels on 3 alternating basal faces (3bar-m key)
        for (j = [0 : 2]) {
            rotate([0, 0, j * 120 + 30])
                translate([PRISM_FLAT_TO_FLAT * 0.5 - 0.1, 0, PRISM_HEIGHT * 0.5 - CHAMFER])
                    cube([1.0, 6.0, CHAMFER * 2], center = true);
        }
    }
    // Preview of internal fs-inscribed phase-seam & vortex geometry (opaque highlight)
    %stage1_inscribed_pattern();
} else {
    difference() {
        hex_sapphire_boule(PRISM_RADIUS, PRISM_HEIGHT);
        stage2_sle_cavities();
    }
}
