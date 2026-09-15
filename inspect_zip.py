import zipfile

zip_path = r"e:\~Works\Cookies\fatel2\datasets\FeEcho4D.zip"
with zipfile.ZipFile(zip_path, 'r') as z:
    all_files = z.namelist()
    
    print(f"Total files in zip: {len(all_files)}")
    
    # Print the first 50 files
    print("\nFirst 50 files:")
    for f in all_files[:50]:
        print(f)
        
    # Print all .cfg files
    cfg_files = [f for f in all_files if f.endswith('.cfg')]
    print(f"\nFound {len(cfg_files)} .cfg files")
    for f in cfg_files[:10]:
        print(f)
        
    # Print some image and mask files
    img_files = [f for f in all_files if 'image' in f.lower() and f.endswith('.png')]
    mask_files = [f for f in all_files if 'mask' in f.lower() and f.endswith('.png')]
    print(f"\nFound {len(img_files)} images and {len(mask_files)} masks")
    if img_files: print("Example image:", img_files[0])
    if mask_files: print("Example mask:", mask_files[0])
