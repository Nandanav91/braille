import cv2
import numpy as np
import torch
from torchvision import transforms
from train_fly_lenet import FlyLeNet
from PIL import Image

# ========= CONFIG =========
IMG_PATH = r"C:\Users\nanda\OneDrive\Pictures\Screenshots\Screenshot 2026-03-17 001943.png"
MODEL_PATH = "fly_lenet_braille.pth"
NUM_CLASSES = 26
MIN_CELL_AREA = 40
# ==========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = FlyLeNet(num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

idx_to_class = {
    0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e', 5: 'f', 6: 'g', 7: 'h', 8: 'i', 9: 'j',
    10: 'k', 11: 'l', 12: 'm', 13: 'n', 14: 'o', 15: 'p', 16: 'q', 17: 'r',
    18: 's', 19: 't', 20: 'u', 21: 'v', 22: 'w', 23: 'x', 24: 'y', 25: 'z'
}

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ================= PREPROCESS =================
def preprocess_line(img_path):

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError("Image not found")

    img = cv2.GaussianBlur(img, (3, 3), 0)

    thresh = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )

    cv2.imwrite("debug_thresh.png", thresh)

    return thresh


#
def segment_cells(line_img):

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(line_img, kernel, iterations=2)

    contours, _ = cv2.findContours(
        dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for cnt in contours:

        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        print("Contour:", x, y, w, h, "Area:", area)

        if area < MIN_CELL_AREA:
            continue

        boxes.append((x, y, w, h))

    # sort left to right
    boxes = sorted(boxes, key=lambda b: b[0])

    cells = []

    for i, (x, y, w, h) in enumerate(boxes):

        cell = line_img[y:y+h, x:x+w]

        cell = cv2.copyMakeBorder(
            cell,
            20, 20, 20, 20,
            borderType=cv2.BORDER_CONSTANT,
            value=0
        )

        cv2.imwrite(f"debug_cell_{i+1}.png", cell)

        cells.append(cell)

    return cells


# ================= PREDICTION =================
def predict_cell(cell):

    pil_img = Image.fromarray(cell)

    tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(tensor)

        probs = torch.softmax(outputs, dim=1)

        pred = probs.argmax(1).item()

        confidence = probs.max().item()

    return idx_to_class[pred], confidence


# ================= MAIN =================
def main():

    line = preprocess_line(IMG_PATH)

    cells = segment_cells(line)

    print("Detected cells:", len(cells))

    predicted_text = ""

    for i, cell in enumerate(cells):

        ch, conf = predict_cell(cell)

        predicted_text += ch

        print(f"Cell {i+1}: {ch}  (confidence {conf:.2f})")

    print("\nPredicted text:", predicted_text)


if __name__ == "__main__":
    main()
