/*
Raspberry Pi HQ camera plate for the OpCon boxes (80 mm, 70 mm corner holes)
- Plate: 80 x 80 x 4 mm (centered on origin)
- 4 corner M3 holes (diameter 3.2 mm), 70 mm apart centre to centre
  (+-35 mm from centre, 5 mm from each edge)
- Central camera hole: 35 mm diameter
- 4 camera mount holes (3.2 mm), on a 30 mm square (+-15 mm from centre),
  matching the HQ camera board's 30 x 30 mm hole pattern
Same as raspi_camera_plate_8cm (Downloads), except the corner holes are 70 mm
apart instead of 60 mm.
Export: openscad -o raspi_camera_plate_8cm_holes70.stl raspi_camera_plate_8cm_holes70.scad
*/
$fn = 96; // circle resolution

// Parameters
plate_size = [80, 80, 4]; // X, Y, Z in mm
plate_thickness = plate_size[2];

corner_hole_spacing = 70; // mm (center-to-center)
corner_hole_offset = corner_hole_spacing/2; // +-35 mm from center
corner_hole_diameter = 3.2; // M3 clearance

camera_hole_diameter = 35; // mm

cam_mount_square = 30; // mm (side length)
cam_mount_offset = cam_mount_square/2; // +-15 mm
cam_mount_hole_diameter = 3.2; // M3 clearance

difference() {
    cube([plate_size[0], plate_size[1], plate_size[2]], center=true);

    // Corner holes (through)
    for (x_sign = [-1, 1]) {
        for (y_sign = [-1, 1]) {
            translate([x_sign*corner_hole_offset, y_sign*corner_hole_offset, 0])
                cylinder(h = plate_thickness + 2, d = corner_hole_diameter, center=true, $fa=30);
        }
    }

    // Central camera hole
    cylinder(h = plate_thickness + 2, d = camera_hole_diameter, center=true);

    // Camera mount holes (square around center)
    for (x_sign = [-1, 1]) {
        for (y_sign = [-1, 1]) {
            translate([x_sign*cam_mount_offset, y_sign*cam_mount_offset, 0])
                cylinder(h = plate_thickness + 2, d = cam_mount_hole_diameter, center=true, $fn=40);
        }
    }
}
