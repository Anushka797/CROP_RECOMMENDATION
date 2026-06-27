from flask import Flask, render_template, request, redirect, url_for, flash, session
import pandas as pd
import numpy as np
import mysql.connector
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from mlxtend.classifier import StackingClassifier
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Conv1D, Flatten

# ================= DATABASE CONNECTION =================
try:
    db = mysql.connector.connect(
        user="root",
        password="root",
        port="3306",
        database="hate_speech"
    )
    cur = db.cursor()
except:
    print("Database connection failed")

# ================= FLASK APP =================
app = Flask(__name__)
app.secret_key = "super_secret_key"

# ================= GLOBAL VARIABLES =================
x_train = None
x_test = None
y_train = None
y_test = None
label_encoder = None
trained_model = None


# ================= BASIC ROUTES =================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/userhome')
def userhome():
    if 'useremail' not in session:
        return redirect(url_for('login'))
    return render_template('userhome.html')


@app.route('/crop')
def crop():
    if 'useremail' not in session:
        return redirect(url_for('login'))
    return render_template('crop.html')


@app.route('/rain')
def rain():
    if 'useremail' not in session:
        return redirect(url_for('login'))
    return render_template('rain.html')


@app.route('/logout')
def logout():
    session.pop('useremail', None)
    return redirect(url_for('login'))


# ================= LOGIN =================

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        useremail = request.form['useremail']
        userpassword = request.form['userpassword']

        sql = "SELECT * FROM users WHERE email=%s AND password=%s"
        cur.execute(sql, (useremail, userpassword))
        data = cur.fetchone()

        if data:
            session['useremail'] = data[2]
            return render_template("userhome.html", myname=data[1])
        else:
            flash("Invalid Email or Password")
            return render_template("login.html")

    return render_template("login.html")


# ================= REGISTRATION =================

@app.route('/registration', methods=['GET', 'POST'])
def registration():
    if request.method == 'POST':
        username = request.form['username']
        useremail = request.form['useremail']
        userpassword = request.form['userpassword']
        conpassword = request.form['conpassword']
        age = request.form['Age']
        contact = request.form['contact']

        if userpassword != conpassword:
            flash("Passwords do not match")
            return render_template("registration.html")

        # Check if email exists
        sql = "SELECT * FROM users WHERE email=%s"
        cur.execute(sql, (useremail,))
        data = cur.fetchone()

        if data:
            flash("Email already exists")
            return render_template("registration.html")

        # Insert user
        sql = "INSERT INTO users (name,email,password,age,contact) VALUES (%s,%s,%s,%s,%s)"
        cur.execute(sql, (username, useremail, userpassword, age, contact))
        db.commit()

        flash("Registered Successfully")
        return redirect(url_for('login'))

    return render_template("registration.html")


# ================= VIEW DATA =================

@app.route('/view')
def view():
    dataset = pd.read_csv('Crop_recommendation.csv')
    return render_template('view.html',
                           columns=dataset.columns.values,
                           rows=dataset.values.tolist())


# ================= PREPROCESS =================

@app.route('/preprocess', methods=['GET', 'POST'])
def preprocess():
    global x_train, x_test, y_train, y_test, label_encoder

    if request.method == "POST":
        size = int(request.form['split']) / 100

        df = pd.read_csv('Crop_recommendation.csv')

        label_encoder = LabelEncoder()
        df['label'] = label_encoder.fit_transform(df['label'])

        x = df.drop('label', axis=1)
        y = df['label']

        x_train, x_test, y_train, y_test = train_test_split(
            x, y, stratify=y, test_size=size, random_state=42
        )

        return render_template('preprocess.html',
                               msg='Data Preprocessed Successfully')

    return render_template('preprocess.html')


# ================= MODEL TRAINING =================

@app.route('/model', methods=['GET', 'POST'])
def model():
    global trained_model

    if x_train is None:
        return render_template('model.html',
                               msg="Please preprocess data first")

    if request.method == "POST":
        s = int(request.form['algo'])

        if s == 1:
            trained_model = DecisionTreeClassifier()
        elif s == 2:
            trained_model = RandomForestClassifier()
        elif s == 3:
            trained_model = AdaBoostClassifier()
        elif s == 4:
            trained_model = XGBClassifier(eval_metric='mlogloss')
        elif s == 5:
            trained_model = SVC()
        elif s == 6:
            model1 = RandomForestClassifier()
            model2 = DecisionTreeClassifier()
            meta = RandomForestClassifier()
            trained_model = StackingClassifier(
                classifiers=[model1, model2],
                meta_classifier=meta
            )
        elif s == 8:   # CNN
            x_train_cnn = x_train.values.reshape(
                (x_train.shape[0], x_train.shape[1], 1))

            model = Sequential()
            model.add(Conv1D(64, 2, activation='relu',
                             input_shape=(x_train_cnn.shape[1], 1)))
            model.add(Dropout(0.2))
            model.add(Flatten())
            model.add(Dense(64, activation='relu'))
            model.add(Dense(len(np.unique(y_train)),
                            activation='softmax'))

            model.compile(optimizer='adam',
                          loss='sparse_categorical_crossentropy',
                          metrics=['accuracy'])

            model.fit(x_train_cnn, y_train,
                      epochs=20, batch_size=32, verbose=0)

            model.save("cnn_model.h5")
            trained_model = "cnn"
        else:
            return render_template('model.html',
                                   msg="Please select valid algorithm")

        # Train non-CNN models
        if trained_model != "cnn":
            trained_model.fit(x_train, y_train)
            y_pred = trained_model.predict(x_test)
            acc = accuracy_score(y_test, y_pred) * 100
        else:
            x_test_cnn = x_test.values.reshape(
                (x_test.shape[0], x_test.shape[1], 1))
            model = load_model("cnn_model.h5")
            loss, acc = model.evaluate(x_test_cnn, y_test, verbose=0)
            acc = acc * 100

        return render_template('model.html',
                               msg=f"Model trained successfully. Accuracy: {acc:.2f}%")

    return render_template('model.html')


# ================= PREDICTION =================

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    global trained_model, label_encoder

    if trained_model is None:
        return render_template('prediction.html',
                               msg="Please train model first")

    if request.method == "POST":
        features = [
            float(request.form['N']),
            float(request.form['P']),
            float(request.form['K']),
            float(request.form['temperature']),
            float(request.form['humidity']),
            float(request.form['ph']),
            float(request.form['rainfall'])
        ]

        input_features = np.array([features])

        # CNN case
        if trained_model == "cnn":
            model = load_model("cnn_model.h5")
            input_features = input_features.reshape((1, 7, 1))
            prediction = model.predict(input_features)
            result = np.argmax(prediction)
        else:
            result = trained_model.predict(input_features)[0]

        crop_name = label_encoder.inverse_transform([result])[0]

        return render_template('prediction.html',
                               msg=f"Recommended Crop: {crop_name}")

    return render_template('prediction.html')


# ================= RUN APP =================

if __name__ == '__main__':
    app.run(debug=True)
