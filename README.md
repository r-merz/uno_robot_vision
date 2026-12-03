# uno_robot_vision
1. Download all files using Code > Download ZIP > Extract all from ZIP file

  Check that all files are inside the ZIP folder: 
  
  uno_card_vision.py
  number_templates/
  card_images/              # optional, but useful for testing
  save_number_templates.py  # optional, but useful if recapturing templates

2. Install Python 3, OpenCV, NumPy
3. Inside the terminal from the copied project folder, create and run a virtual environment using the following commands:
   
  python3 -m venv.venv source
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install opencv-python numpy

  Confirm using the following command: python -c "import cv2, numpy; print('OpenCV:', cv2.__version__)"

4. Run the program from the project folder: python3 uno_card_vision.py

Make sure to allow the program to use the camera. For Mac use System Settings > Privacy & Security > Camera. For others, enable the app that is used to run Python from. 

Debugging: 
Change CAMERA_INDEX to 1 or 2 in the camera = line if camera is not reading or in a different port. Replace cv2.CAP_AVFOUNDATION with CAP_DSHOW for Windows computers. 
