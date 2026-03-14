from flask import Flask,render_template,request
import pickle
import numpy as np
application=Flask(__name__)

scaler=pickle.load(open(r"C:\Users\anshk\Desktop\ML\projects\stock price\pkl_files\model_scaler.pkl","rb"))
model=pickle.load(open(r"C:\Users\anshk\Desktop\ML\projects\stock price\pkl_files\model_reg.pkl","rb"))
@application.route("/",methods=['POST','GET'])
def h():
    return render_template('index.html')

@application.route("/predict",methods=["POST"])
def predict():
    if request.method=='POST':
        open_price= float(request.form['open_price'])
        volume=float(request.form['volume'])
        features=np.array([[open_price,volume]])
        scaled_featue=scaler.transform(features)
        prediction = model.predict(scaled_featue)
    return render_template(
        "index.html",
        prediction_text=f"predicted closing price:{round(prediction[0],2)}"
    )
if __name__=="__main__":
    application.run(debug=True) 