from s04_control_train import controlled, evaluate

if __name__ == "__main__":
    model = controlled()
    for strength in (0.0, 0.5, 1.0, 1.5):
        iou, passed, _ = evaluate(model, strength=strength)
        print(f"strength {strength:3}: map agreement {iou:.3f}, pass rate {passed:.3f}")
