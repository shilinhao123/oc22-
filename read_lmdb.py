import lmdb
import pickle
import io
import torch
import csv
import numpy as np
import os
from tqdm import tqdm


# ====================== 适配低版本 lmdb 的打开方式 ======================
def safe_open_lmdb(path):
    abs_path = os.path.abspath(path)
    print(f"\n🔍 验证路径：{abs_path}")

    if not os.path.exists(abs_path):
        print(f"❌ 路径不存在：{abs_path}")
        return None

    try:
        env = lmdb.open(
            abs_path,
            readonly=True,
            lock=False,
            map_size=1024 * 1024 * 1024 * 5  # 增大映射大小（适配全部样本）
        )
        print(f"✅ 成功打开 LMDB：{os.path.basename(abs_path)}")
        return env
    except lmdb.Error as e:
        print(f"❌ LMDB 打开失败：{e}")
        return None
    except Exception as e:
        print(f"❌ 未知错误：{str(e)[:100]}")
        return None


# ====================== 第一步：扫描并选择 LMDB ======================
# ====================== 第一步：扫描并选择 LMDB（修改后） ======================
ROOT_DIR = os.path.abspath(r"E:\s2ef_total_train_val_test_lmdbs\data\oc22\s2ef-total")

if not os.path.exists(ROOT_DIR):
    print(f"❌ 根目录不存在：{ROOT_DIR}")
    exit()

print(f"📂 根目录：{ROOT_DIR}")
print("📋 所有子文件夹：")
sub_folders = []
for item in os.listdir(ROOT_DIR):
    item_path = os.path.join(ROOT_DIR, item)
    if os.path.isdir(item_path):
        sub_folders.append(item_path)
        print(f"  - {item}")

# 筛选 LMDB 文件夹
valid_lmdb = []
for folder in sub_folders:
    try:
        files = os.listdir(folder)
        has_lmdb_files = any(
            (f.startswith("data") and f.endswith(".lmdb")) or f == "data.mdb" or f == "lock.mdb"
            for f in files
        )
        if has_lmdb_files:
            valid_lmdb.append(folder)
    except:
        continue

if not valid_lmdb:
    print("❌ 未找到任何 LMDB 文件夹")
    exit()

# 列出所有有效LMDB，让用户选择（核心修改）
print("\n✅ 找到以下有效LMDB文件夹：")
for i, lmdb_path in enumerate(valid_lmdb):
    lmdb_name = os.path.basename(lmdb_path)
    print(f"  [{i+1}] {lmdb_name}")

# 输入序号选择
while True:
    try:
        choice = int(input("\n请输入要导出的LMDB序号：")) - 1
        if 0 <= choice < len(valid_lmdb):
            selected_lmdb = valid_lmdb[choice]
            break
        else:
            print(f"❌ 序号无效，请输入 1-{len(valid_lmdb)} 之间的数字")
    except ValueError:
        print("❌ 请输入有效的数字！")

# 验证选定的LMDB是否能打开
env = safe_open_lmdb(selected_lmdb)
if not env:
    print(f"❌ 无法打开选定的LMDB：{os.path.basename(selected_lmdb)}")
    exit()
env.close()

print(f"\n✅ 最终选定：{os.path.basename(selected_lmdb)}")


# ====================== 第二步：核心修复：张量提取 + 字符串转换 ======================
class MockOC22Object:
    def __init__(self):
        self.__dict__ = {}

    def __getitem__(self, key):
        return self.__dict__.get(key)

    def __setitem__(self, key, value):
        self.__dict__[key] = value


class OC22SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except:
            return MockOC22Object


def tensor2str(tensor):
    if tensor is None:
        return ""
    if isinstance(tensor, torch.Tensor):
        arr = tensor.cpu().numpy()
    elif isinstance(tensor, np.ndarray):
        arr = tensor
    else:
        return ""
    if arr.ndim == 1:
        return ",".join([f"{v:.6f}" for v in arr])
    else:
        return ";".join([tensor2str(sub) for sub in arr])


def extract_tensor(obj, key):
    if not hasattr(obj, key):
        return None
    target = getattr(obj, key)

    if target is None:
        return None

    if isinstance(target, MockOC22Object) and hasattr(target, '__dict__'):
        for v in target.__dict__.values():
            if isinstance(v, (torch.Tensor, np.ndarray)):
                return v

    if isinstance(target, (torch.Tensor, np.ndarray)):
        return target

    return None


# ====================== 第三步：CSV 导出 ======================
def export_lmdb_to_csv(lmdb_path, csv_path, max_samples=None):  # 改为默认None
    env = safe_open_lmdb(lmdb_path)
    if not env:
        return False

    with env.begin() as txn:
        try:
            total_samples = txn.stat()['entries']
            print(f"\n📊 检测到 LMDB 总样本数：{total_samples}")  # 显示总样本数
        except:
            total_samples = 0
            print("\n⚠️ 无法获取总样本数，导出所有可读取样本")

        export_num = total_samples if max_samples is None else min(max_samples, total_samples)
        print(f"\n📤 开始导出 {export_num} 个样本...")

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = [
                "样本索引", "sid", "fid", "id标识", "oc22标记",
                "总原子数(natoms)", "吸附原子数(nads)", "晶胞参数(cell)",
                "原子序数(atomic_numbers)", "原子坐标(pos)",
                "固定原子标记(fixed)", "原子标签(tags)", "能量(energy)"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            # 导出全部样本（进度条会显示总数量）
            for idx in tqdm(range(export_num), desc="导出进度", total=export_num):
                value = txn.get(str(idx).encode())
                if not value:
                    continue

                raw_data = OC22SafeUnpickler(io.BytesIO(value)).load()

                row_data = {
                    "样本索引": idx,
                    "sid": raw_data.sid if hasattr(raw_data, 'sid') else -1,
                    "fid": raw_data.fid if hasattr(raw_data, 'fid') else -1,
                    "id标识": raw_data.id if hasattr(raw_data, 'id') else "",
                    "oc22标记": raw_data.oc22 if hasattr(raw_data, 'oc22') else 0,
                    "总原子数(natoms)": raw_data.natoms if hasattr(raw_data, 'natoms') else 0,
                    "吸附原子数(nads)": raw_data.nads if hasattr(raw_data, 'nads') else 0,
                    "晶胞参数(cell)": tensor2str(extract_tensor(raw_data, 'cell')),
                    "原子序数(atomic_numbers)": tensor2str(extract_tensor(raw_data, 'atomic_numbers')),
                    "原子坐标(pos)": tensor2str(extract_tensor(raw_data, 'pos')),
                    "固定原子标记(fixed)": tensor2str(extract_tensor(raw_data, 'fixed')),
                    "原子标签(tags)": tensor2str(extract_tensor(raw_data, 'tags')),
                    "能量(energy)": raw_data.y if (hasattr(raw_data, 'y') and raw_data.y is not None) else ""
                }
                writer.writerow(row_data)

    env.close()
    print(f"\n✅ CSV 导出完成！")
    return True


# ====================== 第四步：执行导出（核心修改：读取全部样本） ======================
lmdb_name = os.path.basename(selected_lmdb)
csv_path = os.path.join(ROOT_DIR, f"oc22_{lmdb_name}_all_data.csv")
# 核心修改：max_samples=None 导出全部样本
export_success = export_lmdb_to_csv(selected_lmdb, csv_path, max_samples=None)

# 验证结果
if export_success and os.path.exists(csv_path):
    file_size = os.path.getsize(csv_path) / 1024 / 1024  # 转 MB（全部样本文件较大）
    print(f"\n🔍 导出结果验证：")
    print(f"   📄 CSV 文件：{csv_path}")
    print(f"   📏 文件大小：{file_size:.2f} MB")
    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        print(f"   📝 总行数：{len(lines)}（含表头）")
        if len(lines) > 1:
            print(f"   📌 第一行数据：{lines[1].strip()[:80]}...")

print("\n🎉 全部样本导出完成！CSV 文件已生成！")