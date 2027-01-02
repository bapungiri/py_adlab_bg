"""Write the Hirose DF40C-70DS-0.4V receptacle footprint (also fits DF40JC-70DS-0.4V(53)).

Land pattern from the Hirose DF40 catalogue, receptacle 1.5 mm stacking height,
'Recommended PCB layout': pitch 0.4, pad 0.2 wide, outer span 3.78, inner gap 2.38
(pad length 0.70, pad centre 1.54 from the axis), B = 13.6 for 70 contacts.
Pad numbering is counter-clockwise like the EIB's DF40C-70DP footprint:
1-35 on one row, 36-70 back along the other. The connector is NOT polarised.
"""
rows = []
for i in range(35):
    rows.append((i + 1, 6.8 - 0.4 * i, 1.54))
    rows.append((36 + i, -6.8 + 0.4 * i, -1.54))
pads = "\n".join(
    f'  (pad "{n}" smd rect (at {x:.2f} {y:.2f}) (size 0.2 0.7) (layers "F.Cu" "F.Paste" "F.Mask"))'
    for n, x, y in sorted(rows))
fp = f'''(footprint "Hirose_DF40C-70DS-0.4V" (version 20241229) (generator "tetrode_plater") (layer "F.Cu")
  (descr "Hirose DF40C-70DS-0.4V(51) / DF40JC-70DS-0.4V(53) receptacle, 70 pins, 0.4 mm, 1.5 mm stack")
  (attr smd)
  (property "Reference" "REF**" (at 0 -3 0) (layer "F.SilkS") (effects (font (size 0.8 0.8) (thickness 0.12))))
  (property "Value" "DF40JC-70DS-0.4V(53)" (at 0 3 0) (layer "F.Fab") (effects (font (size 0.8 0.8) (thickness 0.12))))
  (fp_rect (start -8.3 -1.69) (end 8.3 1.69) (stroke (width 0.1) (type solid)) (fill no) (layer "F.Fab"))
  (fp_rect (start -8.6 -2.2) (end 8.6 2.2) (stroke (width 0.05) (type solid)) (fill no) (layer "F.CrtYd"))
  (fp_line (start -8.4 -1.8) (end -8.4 1.8) (stroke (width 0.12) (type solid)) (layer "F.SilkS"))
  (fp_line (start 8.4 -1.8) (end 8.4 1.8) (stroke (width 0.12) (type solid)) (layer "F.SilkS"))
  (fp_circle (center 7.6 2.4) (end 7.75 2.4) (stroke (width 0.3) (type solid)) (fill yes) (layer "F.SilkS"))
  (fp_circle (center 0 0) (end 13 0) (stroke (width 0.1) (type dash)) (fill no) (layer "F.Fab"))
  (fp_text user "EIB outline (approx.)" (at 0 -12 0) (layer "F.Fab") (effects (font (size 0.8 0.8) (thickness 0.1))))
{pads}
)
'''
open("tetrode_plater.pretty/Hirose_DF40C-70DS-0.4V.kicad_mod", "w").write(fp)
print("footprint written")
