# PyMOL visualization of tmol pocket sidechain repacking on 6Z6A + macrocycle Q9E
# Open from test_examples/tmol_integration_demo/ via: pymol visualize_tmol_repack_pymol.pml

reinitialize
bg_color white
set ray_opaque_background, on
set antialias, 2
set cartoon_fancy_helices, 1
set stick_radius, 0.16

load 6z6a_initial_receptor.pdb, rec_initial
load 6z6a_repacked_receptor.pdb, rec_repacked
load 6z6a_refined_ligand.sdf, q9e_ligand

remove solvent
hide everything

# Receptor cartoon (light gray for reference, pale green tint for repacked)
show cartoon, rec_initial
color gray80, rec_initial
set cartoon_transparency, 0.35, rec_initial

# Highlight repacked pocket residues: orange (initial) vs forest green (repacked)
select pocket_initial, rec_initial and ((chain A and resi 334) or (chain A and resi 363) or (chain A and resi 364) or (chain A and resi 365) or (chain A and resi 380) or (chain A and resi 382) or (chain A and resi 387) or (chain A and resi 414) or (chain A and resi 415) or (chain A and resi 462) or (chain A and resi 508) or (chain A and resi 509) or (chain A and resi 530) or (chain A and resi 555) or (chain A and resi 556) or (chain A and resi 572) or (chain A and resi 577) or (chain A and resi 602) or (chain A and resi 603))
select pocket_repacked, rec_repacked and ((chain A and resi 334) or (chain A and resi 363) or (chain A and resi 364) or (chain A and resi 365) or (chain A and resi 380) or (chain A and resi 382) or (chain A and resi 387) or (chain A and resi 414) or (chain A and resi 415) or (chain A and resi 462) or (chain A and resi 508) or (chain A and resi 509) or (chain A and resi 530) or (chain A and resi 555) or (chain A and resi 556) or (chain A and resi 572) or (chain A and resi 577) or (chain A and resi 602) or (chain A and resi 603))
select pocket_moved_initial, rec_initial and ((chain A and resi 334) or (chain A and resi 363) or (chain A and resi 380) or (chain A and resi 382) or (chain A and resi 414) or (chain A and resi 508) or (chain A and resi 530) or (chain A and resi 555) or (chain A and resi 602))
select pocket_moved_repacked, rec_repacked and ((chain A and resi 334) or (chain A and resi 363) or (chain A and resi 380) or (chain A and resi 382) or (chain A and resi 414) or (chain A and resi 508) or (chain A and resi 530) or (chain A and resi 555) or (chain A and resi 602))

show sticks, pocket_initial and not (name N+C+O)
color tv_orange, pocket_initial and elem C
util.cnc pocket_initial

show sticks, pocket_repacked and not (name N+C+O)
color forest, pocket_repacked and elem C
util.cnc pocket_repacked

# Style macrocycle Q9E ligand in cyan sticks
show sticks, q9e_ligand
color cyan, q9e_ligand and elem C
util.cnc q9e_ligand

# Polar contacts between refined ligand and repacked pocket
distance pocket_hbonds, q9e_ligand, pocket_repacked, mode=2, cutoff=3.5
color tv_yellow, pocket_hbonds
set dash_width, 2.5
set dash_gap, 0.25
hide labels, pocket_hbonds

# Label top displaced pocket residues
label pocket_moved_repacked and name CA, "%s%s" % (resn, resi)
set label_size, 14
set label_color, black

orient q9e_ligand
zoom q9e_ligand, 6.5
