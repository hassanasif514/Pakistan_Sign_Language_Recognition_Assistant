# Pakistan_Sign_Language_Recognition_Assistant
An AI-based Pakistan Sign Language (PSL) recognition system that uses hand landmark extraction and machine learning models to recognise Urdu alphabet gestures and convert them into text in real time.
---
## Asad Khan
- non augmented dataset is in processed_dataset/features.csv
- augmented dataset is in processed_dataset/augmented_features.csv.
- dataset_extraction/visualisation folder has code that i used for my own debugging and understanding.
- raw_datasets folder has the data in json format.
- the dataset_extraction folder has a file named prepare_dataset.py which extracts the dataset from the json files and created features.csv. and it also has a file name augment_dataset.py which takes data from features.csv and adds augmentations and then saves in separate file called augmented_features.csv.
- the camera_pipeline.py takes the image and converts to the targeted format as needed by our model, some changes might be necessary depending upon any further changes made to the dataset such as Z-score normalisation.
## new dataset UAlpha
- the processed_dataset/ualpha contains the processed data.
- it has a group_id to help you wiht data leakage during splitting, class_id for identifying class, handedness for whether its a left hand or right hand (the left hands are already mirrored to right hand no need to do it agian, its jsut for identificaton purposes or incase you wanna train only onright hand). is_original shows whether the image is original or augmented. you may avoid these cols during training, they are jsut meta data. the rest of cols are same. (again u may wanna use z-score normalization).
- the processed_dataset/ualpha also contains the class_id mappings that you may wanna use for showing the urdu alphabet in urdu form or whatever.
- 
