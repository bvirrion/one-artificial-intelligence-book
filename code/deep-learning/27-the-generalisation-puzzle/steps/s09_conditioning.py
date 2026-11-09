from s08_features import sweep

if __name__ == "__main__":
    print("features k   smallest singular value   norm of the fit   test error   ridge 0.1")
    for plain, ridged in zip(sweep(), sweep(ridge=0.1), strict=True):
        print(f"{plain['k']:10,d}{plain['smallest']:26.2e}{plain['norm']:18.1f}"
              f"{plain['test']:13.3f}{ridged['test']:12.3f}")
