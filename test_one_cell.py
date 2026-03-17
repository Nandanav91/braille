import torch
from torchvision import transforms
from PIL import Image

from train_fly_lenet import FlyLeNet  # reuse the same class

# 1. Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FlyLeNet(num_classes=26).to(device)
model.load_state_dict(torch.load("fly_lenet_braille.pth", map_location=device))
model.eval()

# 2. Class index → letter mapping
idx_to_class = {
    0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e', 5: 'f', 6: 'g', 7: 'h', 8: 'i', 9: 'j',
    10: 'k', 11: 'l', 12: 'm', 13: 'n', 14: 'o', 15: 'p', 16: 'q', 17: 'r', 18: 's',
    19: 't', 20: 'u', 21: 'v', 22: 'w', 23: 'x', 24: 'y', 25: 'z'
}

# 3. Same preprocessing as training
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 4. CHANGE this path to any one image from your dataset
img_path = r"C:\Users\nanda\OneDrive\Pictures\Screenshots\Screenshot 2026-03-17 001943.png"

img = Image.open(img_path).convert('L')
img_tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    outputs = model(img_tensor)
    pred_idx = outputs.argmax(1).item()
    pred_letter = idx_to_class[pred_idx]

print("Predicted index:", pred_idx)
print("Predicted letter:", pred_letter)
