
'''
this script intakes all trajectory files in the current working directory and outputs a randomly split training and testing xyz file for MACE MLIP training/fine-tuning.
the user is able to specify the output file names, output directory, and percentage of the data to be used in the test file relative to training.


the user should note that this script randomly shuffles all trajectory files in the directory, and as such, does not eliminate dataset leakage between the training and testing file. 
dataset leakage occurs when there are highly correlated structures in the train and test dataset, and hence can yield optimistic error values during MLIP training.
if the user desires to eliminate dataset leakage in their workflow, they are recommended to refer to mace_dataset_construction_no_leakage.py 
'''

from ase.io import read, iread, write
from ase.io.trajectory import Trajectory
import glob
import os

##### user defined parameters #####
# output filename stem for subsequent file naming
output_stem = 'iteration_1'
# output directory name
output_dir = 'MACE_training_files'
# percentage of dataset for TESTING
test_percentage = 0.20
###################################

# make output directory
os.makedirs(f"{output_dir}", exist_ok=True)

# concatenate all traj files in current working directory
all_frames = []
for file in sorted(glob.glob("*.traj")):
    all_frames.extend(read(file, index=":"))
write(f"{output_dir}/{output_stem}.traj", all_frames)

import random
import math

# randomly shuffle dataset and split into training and testing traj files
selected_numbers = random.sample(range(0, len(all_frames) + 1), math.floor(test_percentage*len(all_frames)))

for i, image in enumerate(iread(f"{output_dir}/{output_stem}.traj")):
    if i in selected_numbers:
        traj = Trajectory(f"{output_dir}/test_{output_stem}.traj", 'a', image)
        traj.write(image)
    else:
        traj = Trajectory(f"{output_dir}/train_{output_stem}.traj", 'a', image)
        traj.write(image)

# write train and test traj files to xyz, retaining ASE energy and forces for MACE MLIP training
for atoms in read(f"{output_dir}/train_{output_stem}.traj", index=":"):
    for key in ["energy", "forces", "stress"]:
        atoms.info.pop(key, None)

write(f"{output_dir}/train_{output_stem}.xyz", atoms, format="extxyz")

for atoms in read(f"{output_dir}/test_{output_stem}.traj", index=":"):
    for key in ["energy", "forces", "stress"]:
        atoms.info.pop(key, None)

write(f"{output_dir}/test_{output_stem}.xyz", atoms, format="extxyz")




