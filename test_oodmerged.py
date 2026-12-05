import os
import shutil

base_dir = r"E:\s2ef_total_train_val_test_lmdbs\data\oc22\s2ef-total\test_ood"
output_dir = r"E:\s2ef_total_train_val_test_lmdbs\data\oc22\s2ef-total\test_oodmerged_lmdb"

# 检查合并目标目录，若已存在先删除再新建
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir)

# 找到所有 .lmdb 和 .lmdb-lock 文件
for fname in os.listdir(base_dir):
    if fname.endswith(".lmdb") or fname.endswith(".lmdb-lock"):
        src = os.path.join(base_dir, fname)
        # 合并时重命名为 data.mdb 和 lock.mdb
        if fname.endswith(".lmdb"):
            dst = os.path.join(output_dir, "data.mdb")
        else:
            dst = os.path.join(output_dir, "lock.mdb")
        # 如果目标已存在，则追加该分片内容，否则直接复制
        with open(src, "rb") as fsrc, open(dst, "ab") as fdst:
            shutil.copyfileobj(fsrc, fdst)
print(f"所有分片已合并到: {output_dir}")