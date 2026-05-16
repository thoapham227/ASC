from Secondstep_classify_nongrid_type import run_pipeline

res = run_pipeline(
  # pallet_id="1778169279", #grid based - no middle front
#pallet_id ="1778165060", #type 3 5 layers full = 40 boxes
# pallet_id ="1778167970", #not grid based, right now pipeline says it is ...
#pallet_id ="1778168466", #type 6 120 box,
# pallet_id ="1778169151", #middle front and back front grid middle front a bit -9 layers, all are full 3 boxes per layer = 27 box total
pallet_id ="1778168743", #newtype

root_dir=r"C:\Users\sesa655336\Downloads\OneDrive_2026-05-13\images for kate consolidation\Batch 2",
)

print("gridbased:        ", res["summary"]["gridbased"])
print("source:           ", res["summary"]["source"])
print("box_count_per_layer (bottom→top):", res["summary"]["box_count_per_layer"])
print("per_layer_capacity:", res["summary"]["per_layer_capacity"])
print("total_box_count:  ", res["step4"]["total_box_count"])
print("violate:          ", res["step4"]["violate"])
if res["step4"].get("reason"):
  print("reason:           ", res["step4"]["reason"])
