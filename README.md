## Bank Fraud Detection using Machine Learning and Neural Networks
### Project description

The aim of this project is to compare selected machine learning and neyral networks algorithms for detecting fraudulent financial transactions.

The project is based on the PaySim dataset, which contains over 6.3 million transaction records generated from real mobile money transaction patterns. 
Due to the dataset size, the project was developed and executed in Visual Studio Code. Attempts to process the complete dataset in Google Colab resulted in memory limitations, preventing all records from being loaded simultaneously.

The project compares traditional machine learning methods with neural networks and evaluates their effectiveness in fraud detection.

### The following preprocessing steps were performed:
- removing unnecessary columns: step, isFlaggedFraud
- removing account identifiers: nameOrig, nameDest
- creating balance difference features
- One-Hot Encoding for transaction type
- feature standardization using StandardScaler
- train-test split 70% / 30%
- handling severe class imbalance using class weights

The following classification models were compared:
- Logistic Regression
- Random Forest
- XGBoost
- Neural Network (Binary Crossentropy)
- Neural Network (Binary Focal Crossentropy)

1. Logistic Regression

Logistic Regression served as the baseline machine learning model. Since the dataset is highly imbalanced, the model was trained using the class_weight='balanced' parameter to increase the importance of fraudulent transactions during learning.
Although Logistic Regression achieved high overall accuracy, it generated a large number of false positive predictions, resulting in very low precision for the fraud class.

Classification Report

![cr_LR](images/RL_cr.jpg)

*Fig. 1. Classification report for the Logistic Regression model.*

Confusion Matrix

![cm_LR](images/RL_cm.jpg)

*Fig. 2. Confusion matrix for the Logistic Regression model.*

Logistic regression achieved a recall of 0.94 for the fraud class, meaning it detected approximately 94% of all actual fraud cases. At the same time, precision was only 0.02, indicating that merely about 2% of the transactions flagged by the model as fraud were actually fraudulent. Consequently, the model generates a very high number of false alarms (False Positives). Despite a high accuracy of 95%, the model does not perform well in practice due to its very low precision in fraud detection.

2. Random Forest

Random Forest is an ensemble learning algorithm based on multiple decision trees. The model was trained using a preprocessing pipeline consisting of StandardScaler, One-Hot Encoding, RandomForestClassifier.

Compared to Logistic Regression, Random Forest significantly reduced classification errors and improved fraud detection performance.

Classification Report

![cr_RF](images/RF_cr.jpg)

*Fig. 3. Classification report for the Random Forest model.*

Confusion Matrix

![cm_RF](images/RF_cm.jpg)

*Fig. 4. Confusion matrix for the Random Forest model.*

The Random Forest model achieved a recall of 0.99, thereby detecting nearly all fraudulent transactions. At the same time, precision rose to 0.08, meaning that approximately 8% of the transactions flagged as suspicious by the model were indeed fraudulent. This represents a noticeable improvement over logistic regression, although the number of false alarms remains high. The F1-score was 0.15, indicating a moderate improvement in classification quality.


3. XGBoost

XGBoost achieved the best overall performance among all tested models.

The model was configured with: 300 estimators, maximum tree depth = 6, learning rate = 0.1, subsampling, class imbalance handling using scale_pos_weight.

XGBoost provided an excellent balance between fraud detection Recall and minimizing false alarms Precision.

Classification Report

![cr_xgboost](images/xgboost_cr.jpg)

*Fig. 5. Classification report for the XGBoost model.*

Confusion Matrix

![cm_xgboost](images/xgboost_cm.jpg)

*Fig. 6. Confusion matrix for the XGBoost model.*

The XGBoost model achieved the best results. It attained a recall of 0.99 matching the Random Forest model—by detecting virtually all instances of fraud. At the same time, precision rose to 0.44, meaning that nearly 44% of transactions flagged as fraud were indeed fraudulent. Compared to the other models, this represents a significantly lower number of false alarms. The model also achieved the highest F1-score of 0.61, demonstrating the best balance between fraud detection effectiveness and the minimization of misclassifications. The model's accuracy was 99.83%, though precision, recall, and the F1-score are of greater importance for this specific problem.

4.  Neural Network Binary Crossentropy

The first neural network uses the standard Binary Crossentropy loss function. Because fraudulent transactions are extremely rare, class weights were applied during training.
This model achieved very high Recall but generated many false positive predictions.

Classification Report

![cr_model1](images/Model1_cr.jpg)

*Fig. 7. Classification report for the NN Binary Crossentropy model.*

Confusion Matrix

![cm_model1](images/Model1_cm.jpg)

*Fig. 8. Confusion matrix for the NN Binary Crossentropy model.*

Loss vs Val_loss

![loss_model1](images/Model1_loss.jpg)
*Fig. 9. Training and validation loss during neural network training.*

Accuracy vs Val_accuracy

![acc_model1](images/Model1_acc.jpg)

*Fig. 10. Training and validation accuracy during neural network training.*

The recall value was approximately 95%, meaning the model identifies the vast majority of fraud attempts. At the same time, precision for the fraud class is only 4%, indicating that only a small fraction of transactions flagged as fraud were actually fraudulent. Consequently, the model generates a significant number of false alarms.
Despite a relatively high accuracy of 96.96%, the accuracy metric is insufficient for evaluating the model's quality in this case, as the dataset is highly imbalanced and the vast majority of transactions are legitimate. The recall and precision values ​​for the fraud class are far more important.

5. Neural Network Binary Focal Crossentropy

The second neural network replaces Binary Crossentropy with Binary Focal Crossentropy. Focal Loss emphasizes difficult examples during training and reduces the impact of the dominant majority class.
As a result fewer: false positives, higher precision, slightly lower recall. This demonstrates the classical trade-off between Precision and Recall.

Classification Report

![cr_model2](images/Model2_cr.jpg)

*Fig. 11. Classification report for the NN Binary Focal Crossentropy model.*

Confusion Matrix

![cm_model2](images/Model2_cm.jpg)

*Fig. 12. Confusion matrix for the NN Binary Focal Crossentropy model.*

Loss vs Val_loss

![loss_model2](images/Model2_loss.jpg)

*Fig. 13. Training and validation loss during neural network training.*

Accuracy vs Val_accuracy

![acc_model2](images/Model2_acc.jpg)

*Fig. 14. Training and validation accuracy during neural network training.*

The second version of the neural network achieved a significant improvement in the classification quality of legitimate transactions. The number of false alarms dropped from 57 977 to 9 744 a reduction of 48 233 cases. Simultaneously, the precision value rose from 0.04 to 0.18, representing a more than fourfold improvement in fraud detection precision. However, this improvement came at the cost of reduced fraud detection effectiveness. The recall value fell from 95% to 86%, and the number of undetected fraud cases increased from 120 to 347. This indicates that the model is more cautious during classification and flags transactions as fraudulent less frequently; while this limits the number of false alarms, it also allows a greater number of actual fraud cases to go undetected.


### Summary
This project demonstrates the application of both classical machine learning and Neural Networks techniques for detecting fraudulent financial transactions on the highly imbalanced PaySim dataset containing 
over 6.3 million records. Among all evaluated algorithms, XGBoost achieved the best overall performance, combining very high fraud detection capability with a relatively small number of false alarms. 
The experiments with neural networks demonstrated that changing the loss function from Binary Crossentropy to Binary Focal Crossentropy significantly reduced false positives, 
although at the cost of a lower recall. This highlights the practical trade-off between minimizing false alarms and maximizing fraud detection.
