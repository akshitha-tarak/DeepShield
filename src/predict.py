import torch
from torchvision import transforms
from src.model import get_model

DEVICE = "cpu"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def load_detector():
    checkpoint = torch.load(
        "models/best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model = get_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint["class_names"]

def predict_image(image, model, classes):
    image = image.convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)[0]

    index = probs.argmax().item()

    results = {
        classes[i]: round(probs[i].item() * 100, 2)
        for i in range(len(classes))
    }

    return classes[index], results