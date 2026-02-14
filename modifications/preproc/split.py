import os 
import random 
import shutil 

def split_dataset(base_dir):
    # Set the seed for reproducibility
    random.seed(42)  
    
    dst_directory = os.path.join(base_dir, "new_split")
    src_directory = os.path.join(base_dir, "Augmented Dataset - 1000 Each")
    class_directories = ["boneanomaly", "fracture", "softtissue"]
    train_ratio = 0.8
    val_ratio = 0.2
    
    for i, class_dir in enumerate(class_directories):
        class_path = os.path.join(src_directory, class_dir)

        train_path = os.path.join(dst_directory, "train", str(i))
        val_path = os.path.join(dst_directory, "val", str(i))
        
        os.makedirs(train_path)
        os.makedirs(val_path)
        
        files = os.listdir(class_path)
        random.shuffle(files)

        total_files = len(files)
        train_split = int(total_files * train_ratio)
        val_split = int(total_files * val_ratio)

        train_files = files[:train_split]
        val_files = files[train_split:]

        for file in train_files:
            src = os.path.join(class_path, file)
            dst = os.path.join(train_path, file)
            shutil.copy(src, dst)
            
        for file in val_files:
            src = os.path.join(class_path, file)
            dst = os.path.join(val_path, file)
            shutil.copy(src, dst)



def check_duplicates(dir1, dir2):
    files1 = os.listdir(dir1)
    files2 = os.listdir(dir2)
    count = 0

    for file1 in files1:
        for file2 in files2:
            if file1 == files2:
                print(file1)
                count += 1

    print(count)
    

if __name__ == '__main__':
    # split_dataset('/cluster/home/ammaa/Downloads/Ammars/Dataset')
    check_duplicates("/cluster/home/ammaa/Downloads/Ammars/Dataset/new_split/train/1/", "/cluster/home/ammaa/Downloads/Ammars/Models/Split_500/test/1")