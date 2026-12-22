import timm

models = [
    "mobilenetv4_conv_small.e2400_r224_in1k",
    "fastvit_t8.apple_in1k",
    "efficientvit_m0",
]

for name in models:
    print("=" * 60)
    print(name)

    model = timm.create_model(
        name,
        pretrained=True,
        num_classes=2
    )

    model.eval()

    print("SUCCESS")
    print("Parameters:",
          sum(p.numel() for p in model.parameters()))