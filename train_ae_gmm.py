import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.mixture import GaussianMixture
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Для поддержки .mat файлов (часто используется в оригинальном ModelNet)
try:
    import scipy.io as sio
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ==========================================
# 1. АРХИТЕКТУРА 3D АВТОЭНКОДЕРА (для 32x32x32)
# ==========================================

class Encoder3D(nn.Module):
    def __init__(self, latent_dim=128):
        super(Encoder3D, self).__init__()
        self.encoder = nn.Sequential(
            # Input: 1x32x32x32
            nn.Conv3d(1, 32, kernel_size=4, stride=2, padding=1),  # -> 16x16x16
            nn.BatchNorm3d(32),
            nn.ReLU(),
            
            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1), # -> 8x8x8
            nn.BatchNorm3d(64),
            nn.ReLU(),
            
            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1), # -> 4x4x4
            nn.BatchNorm3d(128),
            nn.ReLU(),
            
            nn.Conv3d(128, 256, kernel_size=4, stride=2, padding=1), # -> 2x2x2
            nn.BatchNorm3d(256),
            nn.ReLU(),
            
            nn.Conv3d(256, 512, kernel_size=4, stride=2, padding=1), # -> 1x1x1
            nn.BatchNorm3d(512),
            nn.ReLU(),
            
            nn.Flatten(),
            nn.Linear(512, latent_dim)
        )

    def forward(self, x):
        return self.encoder(x)

class Decoder3D(nn.Module):
    def __init__(self, latent_dim=128):
        super(Decoder3D, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.Unflatten(1, (512, 1, 1, 1)),
            
            nn.ConvTranspose3d(512, 256, kernel_size=4, stride=2, padding=1), # -> 2x2x2
            nn.BatchNorm3d(256),
            nn.ReLU(),
            
            nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1), # -> 4x4x4
            nn.BatchNorm3d(128),
            nn.ReLU(),
            
            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),  # -> 8x8x8
            nn.BatchNorm3d(64),
            nn.ReLU(),
            
            nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1),   # -> 16x16x16
            nn.BatchNorm3d(32),
            nn.ReLU(),
            
            nn.ConvTranspose3d(32, 1, kernel_size=4, stride=2, padding=1),    # -> 32x32x32
            nn.Sigmoid() # Выход от 0 до 1 (вероятность наличия вокселя)
        )

    def forward(self, z):
        return self.decoder(z)

# ==========================================
# 2. ЗАГРУЗКА ДАННЫХ С АВТО-ДАУНСЭМПЛИНГОМ
# ==========================================

def load_voxel_dataset(folder_path, force_grid_size=32):
    """
    Загружает вокселизированные данные и автоматически приводит их к размеру force_grid_size.
    """
    data = []
    file_paths = (glob.glob(os.path.join(folder_path, "*.npy")) + 
                  glob.glob(os.path.join(folder_path, "*.npz")) + 
                  (glob.glob(os.path.join(folder_path, "*.mat")) if HAS_SCIPY else []))
    
    if not file_paths:
        raise FileNotFoundError(f"Не найдено файлов .npy, .npz или .mat в папке '{folder_path}'.")
        
    print(f"Найдено файлов: {len(file_paths)}. Загрузка...")
    
    for file_path in file_paths:
        try:
            if file_path.endswith('.npy'):
                voxel = np.load(file_path)
            elif file_path.endswith('.npz'):
                archive = np.load(file_path)
                voxel = archive[archive.files[0]] # Берем первый массив
            elif file_path.endswith('.mat'):
                mat_data = sio.loadmat(file_path)
                keys = [k for k in mat_data.keys() if not k.startswith('__')]
                voxel = mat_data[keys[0]]
            
            # Убираем лишнюю размерность, если она есть (например, (1, 64, 64, 64))
            if voxel.ndim == 4 and voxel.shape[0] == 1:
                voxel = voxel[0]
                
            voxel = voxel.astype(np.float32)
            voxel = np.clip(voxel, 0.0, 1.0)
            data.append(voxel)
        except Exception as e:
            print(f"Ошибка при загрузке {file_path}: {e}")
            
    if not data:
        raise ValueError("Не удалось загрузить ни одного корректного файла.")
        
    data = np.array(data, dtype=np.float32)
    
    # Добавляем размерность канала: (N, 1, D, H, W)
    if len(data.shape) == 4:
        data = data[:, np.newaxis, ...]
    
    current_size = data.shape[-1]
    if current_size != force_grid_size:
        print(f"-> Даунсэмплинг данных с {current_size}x{current_size}x{current_size} до {force_grid_size}x{force_grid_size}x{force_grid_size} для экономии памяти...")
        if current_size == 64 and force_grid_size == 32:
            # Быстрый даунсэмплинг для бинарных вокселей (аналог Max Pooling 2x2x2)
            data = data[:, :, ::2, ::2, ::2]
        else:
            print(f"Предупреждение: Авто-даунсэмплинг реализован только для 64->32. Оставлен размер {current_size}.")
            force_grid_size = current_size
            
    print(f"Успешно загружено {len(data)} образцов. Итоговая форма: {data.shape}")
    return data, force_grid_size

# ==========================================
# 3. ОБУЧЕНИЕ АВТОЭНКОДЕРА
# ==========================================

def train_autoencoder(encoder, decoder, dataloader, epochs=20, lr=1e-3, device='cpu'):
    encoder.to(device)
    decoder.to(device)
    
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = optim.Adam(params, lr=lr)
    criterion = nn.BCELoss()
    
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            x = batch[0].to(device)
            
            optimizer.zero_grad()
            z = encoder(x)
            x_recon = decoder(z)
            
            loss = criterion(x_recon, x)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(dataloader):.4f}")
        
    return encoder, decoder

# ==========================================
# 4. ГЛАВНЫЙ СКРИПТ
# ==========================================

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Используемое устройство: {device}")
    
    LATENT_DIM = 128
    N_COMPONENTS = 3 # Для 1 класса (стулья) 3 компонент GMM достаточно для охвата вариативности
    DATASET_FOLDER = "chair"
    
    print("1. Загрузка данных...")
    try:
        # force_grid_size=32 гарантирует совместимость с архитектурой и экономит VRAM
        real_data, grid_size = load_voxel_dataset(DATASET_FOLDER, force_grid_size=32)
    except Exception as e:
        print(f"Ошибка загрузки данных: {e}")
        print("Запуск в тестовом режиме с синтетическими данными...")
        grid_size = 32
        mock_data = []
        for _ in range(200):
            v = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
            c = grid_size // 2
            r = np.random.randint(5, grid_size // 3)
            for x in range(grid_size):
                for y in range(grid_size):
                    for z in range(grid_size):
                        if (x-c)**2 + (y-c)**2 + (z-c)**2 <= r**2:
                            v[x, y, z] = 1.0
            mock_data.append(v)
        real_data = np.array(mock_data)[:, np.newaxis, ...]

    # Batch size 16 оптимален для 32x32x32. Если будет CUDA Out Of Memory, уменьшите до 8.
    batch_size = 16
    dataset = TensorDataset(torch.tensor(real_data))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    print("2. Инициализация моделей...")
    encoder = Encoder3D(latent_dim=LATENT_DIM)
    decoder = Decoder3D(latent_dim=LATENT_DIM)
    
    print("3. Обучение Автоэнкодера...")
    encoder, decoder = train_autoencoder(encoder, decoder, dataloader, epochs=30, lr=1e-3, device=device)
    
    print("4. Сбор латентных векторов и обучение GMM...")
    latent_codes = []
    encoder.eval()
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            z = encoder(x)
            latent_codes.append(z.cpu().numpy())
            
    latent_codes = np.vstack(latent_codes)
    print(f"Форма латентных кодов: {latent_codes.shape}")
    
    gmm = GaussianMixture(n_components=N_COMPONENTS, covariance_type='full', random_state=42)
    gmm.fit(latent_codes)
    print("GMM успешно обучена!")
    
    print("5. Генерация новой 3D модели...")
    z_new, _ = gmm.sample(n_samples=1)
    z_new_tensor = torch.tensor(z_new, dtype=torch.float32).to(device)
    
    decoder.eval()
    with torch.no_grad():
        generated_voxel = decoder(z_new_tensor).cpu().numpy()[0, 0] 
        
    generated_voxel = (generated_voxel > 0.5).astype(bool)
    
    print("6. Визуализация результата...")
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.voxels(generated_voxel, facecolors='cyan', edgecolor='k', alpha=0.8)
    ax.set_title("Сгенерированный стул (сэмпл из GMM)")
    
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    
    plt.show()