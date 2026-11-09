"""A new file: grade the shape test the only honest way, by planting bugs and counting the ones it catches. Ten
mutants of the model and the training loop; a test catches a mutant when it fails or crashes on it."""
from kit import grade, show
from s01_shape import test_shape

if __name__ == "__main__":
    show(grade([test_shape]))
