import joblib
from flask import Blueprint, render_template, request
from PIL import UnidentifiedImageError

from leaf_model import MODEL, detect_leaf_disease

views = Blueprint('views', __name__)
saved = joblib.load(MODEL)


@views.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'GET':
        return render_template('home.html')
    file = request.files.get('file')
    try:
        if not file or not file.filename:
            raise ValueError
        return render_template('home.html', result=detect_leaf_disease(file.stream, saved))
    except (UnidentifiedImageError, ValueError, OSError):
        return render_template('home.html', error='Please choose a photo (jpg or png).'), 400
