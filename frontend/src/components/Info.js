import './Info.css';

function Info() {
  return (
    <div className="info-bg">
      <div className="info-card">
        <h2>Project Information</h2>
        <p>
          <b>SentimentScope</b> is a full-stack web application developed to perform sentiment analysis on social media content. The system uses machine learning techniques to determine whether the input text expresses positive, negative, or neutral sentiment.<br /><br />

          <b>Project Motivation:</b> Social media platforms generate vast volumes of opinion-rich data. This project aims to leverage that data to extract user sentiment, which can help in brand monitoring, public opinion analysis, and social research.<br /><br />

          <b>How it works:</b>
          <ul>
            <li>Frontend: React.js for real-time text input and result display</li>
            <li>Backend: Flask (Python) serving a trained sentiment model</li>
            <li>Model: Random Forest Classifier trained on labeled social media posts</li>
            <li>Live prediction and instant feedback with result visualization</li>
          </ul>

          <b>Machine Learning Models Used:</b>
          <ul>
            <li><b>Random Forest</b> – Best performance<br />
              Training Accuracy: 99.92%<br />
              Validation Accuracy: 95.38%<br />
              F1 Score: 0.622<br />
              Confusion Matrix: [[7318, 114], [255, 304]]
            </li><br />
            <li><b>Logistic Regression</b><br />
              Training Accuracy: 98.49%<br />
              Validation Accuracy: 94.32%<br />
              F1 Score: 0.599<br />
              Confusion Matrix: [[7198, 234], [220, 339]]
            </li><br />
            <li><b>Decision Tree</b><br />
              Training Accuracy: 99.92%<br />
              Validation Accuracy: 93.05%<br />
              F1 Score: 0.525<br />
              Confusion Matrix: [[7129, 303], [252, 307]]
            </li>
          </ul>

          <b>Technologies Used:</b><br />
          React.js, Flask, scikit-learn, NLTK, Pandas, NumPy, HTML/CSS<br /><br />

          <b>Dataset:</b> Preprocessed social media comments labeled for sentiment polarity (positive or negative). NLTK was used for tokenization and cleaning, and TF-IDF was applied for feature extraction.<br /><br />

          <b>Key Findings:</b> The Random Forest Classifier outperformed other models in terms of validation accuracy and F1 score, making it the most reliable for sentiment classification tasks on informal, user-generated content.<br /><br />

          <b>Limitations:</b> The model struggles with detecting sarcasm and highly context-dependent sentiments. It's also limited to binary classification (positive/negative) in this implementation.<br /><br />

          <b>Future Work:</b> Expand the sentiment classes to include neutral sentiment, integrate deep learning models (e.g., RoBERTa), and improve handling of nuanced language such as sarcasm.<br /><br />

          <b>For more details, see the project README or contact the author.</b>
        </p>
      </div>
    </div>
  );
}

export default Info;