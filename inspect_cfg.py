import zipfile

zip_path = r"e:\~Works\Cookies\fatel2\datasets\FeEcho4D.zip"
with zipfile.ZipFile(zip_path, 'r') as z:
    with z.open("FeEcho4D/FeEcho4D_Annotated/Patient001/Patient001_info.cfg") as f:
        print(f.read().decode('utf-8'))
