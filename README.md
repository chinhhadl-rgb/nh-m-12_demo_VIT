# Fruit Vision Transformer

Project nhan dien trai cay bang Vision Transformer voi Flask web UI.

## Cau truc dataset

Dataset dang duoc cau hinh tai:

```text
C:\Users\HA TRIEU CHINH\Downloads\dataset_vision_tranfomer\Fruits Classification
```

Thu muc can co dang:

```text
train/Apple, train/Banana, ...
valid/Apple, valid/Banana, ...
test/Apple, test/Banana, ...
```

## Cai dat

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Huan luyen model

```powershell
python train.py
```

Sau khi chay xong, model va chi so duoc luu trong `artifacts/`:

- `fruit_vit.pth`
- `metrics.json`
- `class_names.json`

Co the doi so epoch:

```powershell
python train.py --epochs 12 --batch-size 8
```

## So sanh voi model nhe

Trong 4 model CNN, EfficientNet-B0, DenseNet-121, ResNet-50, script se dem so tham so va chon 2 model nhe nhat. Mac dinh ket qua se la CNN va EfficientNet-B0, sau do huan luyen so sanh voi Vision Transformer:

```powershell
python train.py --compare-lightweight
```

Ket qua so sanh duoc luu tai:

- `artifacts/model_comparison.json`
- `artifacts/fruit_simple_cnn.pth`
- `artifacts/fruit_efficientnet_b0.pth`

## Chay web

```powershell
python app.py
```

Mo trinh duyet tai:

```text
http://127.0.0.1:5000
```

Web co chuc nang tai anh, chup anh bang camera, du doan loai trai cay va hien thi Accuracy, Precision, Recall, F1-score tu tap test.
