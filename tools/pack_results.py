"""打包结果脚本：将 dataset1_result.csv 和 dataset2_result.csv 打包为 result.zip"""
import os
import zipfile
import sys

base = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base, 'data')

zip_path = os.path.join(base, 'result.zip')
files_to_pack = []

for ds in ['dataset1', 'dataset2']:
    src = os.path.join(data_dir, ds, f'{ds}_result.csv')
    if os.path.exists(src):
        dst_name = f'{ds}.csv'
        files_to_pack.append((src, dst_name))
        print(f'✅ Found: {ds}_result.csv')
    else:
        # Check if there's a result file from any source
        possible_paths = [
            os.path.join(data_dir, ds, f'{ds}_result.csv'),
            os.path.join(base, f'{ds}_result.csv'),
        ]
        found = False
        for p in possible_paths:
            if os.path.exists(p):
                files_to_pack.append((p, f'{ds}.csv'))
                print(f'✅ Found: {p}')
                found = True
                break
        if not found:
            print(f'❌ Missing: {ds}_result.csv (will be excluded from zip)')

if not files_to_pack:
    print('No result files found! Run training first.')
    sys.exit(1)

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for src_path, arcname in files_to_pack:
        zf.write(src_path, arcname)
        print(f'  Added: {arcname}')

print(f'\n✅ Created: {zip_path}')
print(f'   Size: {os.path.getsize(zip_path) / 1024:.1f} KB')
