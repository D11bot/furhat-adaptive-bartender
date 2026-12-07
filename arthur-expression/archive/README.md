# Earlier webcam experiments

I used these Kaggle cells to work out how to detect, align and classify faces in the webcam recordings. They show how I moved from a Haar detector and a DINOv3 classifier to the later YuNet and HSEmotion experiments.

- `early_notebook_cells.py` collects my October and November notebook cells. I trained a linear SVM on DINOv3 features, exported the first Windows webcam demo, and compared face detection and expression classification on recorded clips. The notebook notes appear as Python comments.
- `E9_E10_hsemotion_first_look_and_rating_sheets_P02_P03.py` contains my first HSEmotion comparison and the blind rating procedure that I adapted for Phase 3.

You don't need these files to reproduce the results. The [numbered experiments](../experiments/) contain the later comparisons.
