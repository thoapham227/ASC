import sys

filepath = "0_consolidation_code/Firststep_matrix_building_decide_gridbasedornot.py"

with open(filepath, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Show what line 840 (index 839) currently contains
print(f"Original line 840: {repr(lines[839])}")

# Fix line 840
lines[839] = '    depth_lens = [len(sides[s][-1]) for s in ("Side2", "Side4") if sides[s]]\n'

with open(filepath, 'w', encoding='utf-8') as f:
    f.writelines(lines)

print(f"New line 840: {repr(lines[839])}")
print("Fixed!")

