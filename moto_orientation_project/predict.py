import argparse
from pathlib import Path
import pandas as pd
import os
import torch
from torchvision.models import resnet18
from torchvision import transforms
from PIL import Image

CLASSES = [0, 90, 180, 270]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def load_trained_model(model_path, device, num_classes=4):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Не знайдено файл моделі: {model_path}")

    model = resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

def main():
    ap = argparse.ArgumentParser(
        description="Інференсу детекції орієнтації зображень мото-транспорту"
    )
    
    ap.add_argument("--images_dir", type=Path,help="Шлях до папки з зображеннями")

    ap.add_argument("--out_csv", type=Path, default=Path("alina_oleshchuk.csv"),
                    help="Ім'я вихідного CSV (за замовчуванням: alina_oleshchuk.csv)")

    args = ap.parse_args()
    
    images = [p for p in args.images_dir.rglob("*") if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=load_trained_model("resnet_trained.pth", device, num_classes=4)
    
    results = []
    for img_path in images:
        
        image = Image.open(img_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device) 

        with torch.no_grad():
            output = model(image)
            pred_class = CLASSES[torch.argmax(output, dim=1).item()]

        results.append({
            'filename': img_path.name,
            'predicted': pred_class
        })

    df = pd.DataFrame(results)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False, encoding="utf-8")
    
    print(f"[OK] Знайдено зображень: {len(images)}")
    print(f"[OK] Записано у CSV: {args.out_csv}")

if __name__ == "__main__":
    main()