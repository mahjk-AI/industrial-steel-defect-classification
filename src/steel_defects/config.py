"""One stable label order shared by training and inference."""
CLASS_TO_ID = {
    "crazing": 0,
    "inclusion": 1,
    "patches": 2,
    "pitted_surface": 3,
    "rolled-in_scale": 4,
    "scratches": 5,
}
ID_TO_NAME = {value: key for key, value in CLASS_TO_ID.items()}
NUM_CLASSES = len(CLASS_TO_ID)
SEED = 42
IMAGE_SIZE = 224
