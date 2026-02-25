# Problem Statement

# Context
# AllLife Bank is a US bank that has a growing customer base. The majority of these customers are liability customers (dep
# A campaign that the bank ran last year for liability customers showed a healthy conversion rate of over 9% success. This
# You as a Data scientist at AllLife bank have to build a model that will help the marketing department to identify the po

# Objective
# To predict whether a liability customer will buy personal loans, to understand which customer attributes are most signif

# Data Dictionary
# * `ID`: Customer ID
# * `Age`: Customer’s age in completed years
# * `Experience`: #years of professional experience
# * `Income`: Annual income of the customer (in thousand dollars)
# * `ZIP Code`: Home Address ZIP code.
# * `Family`: the Family size of the customer
# * `CCAvg`: Average spending on credit cards per month (in thousand dollars)
# * `Education`: Education Level. 1: Undergrad; 2: Graduate;3: Advanced/Professional
# * `Mortgage`: Value of house mortgage if any. (in thousand dollars)
# * `Personal_Loan`: Did this customer accept the personal loan offered in the last campaign? (0: No, 1: Yes)
# * `Securities_Account`: Does the customer have securities account with the bank? (0: No, 1: Yes)
# * `CD_Account`: Does the customer have a certificate of deposit (CD) account with the bank? (0: No, 1: Yes)
# * `Online`: Do customers use internet banking facilities? (0: No, 1: Yes)
# * `CreditCard`: Does the customer use a credit card issued by any other Bank (excluding All life Bank)? (0: No, 1: Yes)

# Importing necessary libraries

# Installing the libraries with the specified version.
!pip install numpy==1.25.2 pandas==1.5.3 matplotlib==3.7.1 seaborn==0.13.1 scikit-learn==1.2.2 sklearn-pandas==2.2.0 -q --user

# **Note**:
# 1. After running the above cell, kindly restart the notebook kernel (for Jupyter Notebook) or runtime (for Google Colab)
# 2. On executing the above line of code, you might see a warning regarding package dependencies. This error message can b

# import libraries for data manipulation
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split  #to split data
from sklearn.preprocessing import LabelEncoder  #to convert categorical data, or text data, into numerical data
from sklearn.preprocessing import OneHotEncoder #to convert the categorical feature into a one-hot encoded format
from sklearn.tree import DecisionTreeClassifier, plot_tree #Libraries to build decision tree classifier. #(Plot_tree) visualize a decision tree
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score  #To get diferent metric scores
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay #is a table used to evaluate the performance of a model
from sklearn.preprocessing import StandardScaler #used to standardize or scale numerical features in your dataset

# import libraries for data visualization
import matplotlib.pyplot as plt
import seaborn as sns

# *   Imported package Pandas is used for data manipulation and analysis
# *   Imported package numpy is used for numerical computation
# *   Imported package plt provides wide range of static plots
# *   Imported sns is a data visualization library based on Matplotlib
# *   Imported train_train_test from sklearn.model_selection to split data

# Loading the dataset

# from google.colab import drive  # Remove if not using Colab
# drive.mount('/content/drive') #Mount the drive  # Remove if not using Colab

df = pd.read_csv('/content/drive/MyDrive/Colab Notebooks/Loan_Modelling.csv')  #Read a csv file located at the path
loan_data = df.copy()  #Create a copy of the Dataframe df and assign it to a variable loan_data
loan_data.head(5)  #Displays first five rows of the dataframe

# Head function display first five rows of the data .

# Data Overview

# * Observations
# * Sanity checks

loan_data.shape  #shape will return rows & column of data frame

# **Observation:**
# Total number of rows & column present in dataframe are :
# *   5000 rows
# *   14 column

loan_data.info()   # Info method, provide quick overview of the dataframe

# **Observations:**
# Following observation are made using data.info
# 1.   There are total of 5000 rows and 14 column in the dataframe
# 2.   There are no missing value present
# 3.   Only one column (CCAvg) have datatype float64
# 4.   Rest all columns (ID, Age, Experience, Income, ZIPCode, Family, Education, Mortgage, Personal_Loan, Securities_Acco
# 5.   Memory usage is : 547.0 KB

loan_data.isnull().sum()   #sum of null values per column

# **Observations:**
# Based on the output of the method, the data frame does not contain any missing values. The dataset is complete, with no 

loan_data.duplicated().sum()  #Used to find and count the number of duplicate rows in the Dataframe

# **Observation:**
# Based on the output of the method, the data frame does not contain any duplicate values.

loan_data.describe(include='all').T   # used to generate descriptive statistics of the dataframe (.T will transpose the dataframe, swapping rows and columns)

# **Observation:**
# By using describe function we can get the count , mean, min, median, std deviation , max value
# From this we can conlcude that:
# 1. The ID is unique, with a total count of 5,000.
# 2. The average age is 45, and the median age is 45, indicating the data is not much skewed. The maximum age is 67.
# 3. The average experience is 20 years, and the median experience is also 20 years. However, the minimum experience shows
# 4. The average income is 73, while the median income is 64. Since the mean is greater than the median, the data is right
# 5. The mean Zipcode is 93,169, and the median Zipcode is 93,437, indicating that the data is slightly right-skewed.
# 6. The average family size is 2.3, and the median family size is 2, suggesting that the data is left-skewed. The maximum
# 7. The mean CCAvg is 1.9, and the median CCAvg is 1.5, indicating the data is slightly right-skewed. The maximum CCAvg i
# 8. Education is a categorical variable with the following values:
# 1: Undergrad
# 2: Graduate
# 3: Advanced/Professional
# 9. The mean Mortgage is 56, while the median Mortgage is 0. This suggests the presence of outliers, as the mean is great
# 10. Personal_Loan is a categorical variable with the following values:
# 1: Customer accepted the personal loan offered in the last campaign.
# 0: Customer did not accept the personal loan.
# 11. Securities_Account is a categorical variable with the following values:
# 1: Customer has a securities account.
# 0: Customer does not have a securities account.
# 12. CD_Account is a categorical variable with the following values:
# 1: Customer has a CD account.
# 0: Customer does not have a CD account.
# 13. Online is a categorical variable with the following values:
# 1: Customer uses online banking.
# 0: Customer does not use online banking.
# 14. CreditCard is a categorical variable with the following values:
# 1: Customer uses a credit card issued by another bank.
# 0: Customer does not use a credit card issued by another bank.

print(f'There are {len(loan_data[loan_data["Experience"] < 0])} rows with a negative value for Experience')


# **Observation:**
# There are 52 rows in the dataset where the "Experience" values are negative, which is not logically possible. This issue

#Replacing the negative Experience value with median

# Calculate the median of 'Experience' (excluding negative values)
median_experience = loan_data[loan_data['Experience'] >= 0]['Experience'].median()

# Replace negative values with the median
loan_data.loc[loan_data['Experience'] < 0, 'Experience'] = median_experience
print(f'After replacing the value there are {len(loan_data[loan_data["Experience"] < 0])} rows with a negative value')

# **Observation:**
# Upon replacing the negative values with the median, the dataset now contains no negative values.

# Exploratory Data Analysis.

# - EDA is an important part of any project involving data.
# - It is important to investigate and understand the data better before building a model with it.
# - A few questions have been mentioned below which will help you approach the analysis in the right manner and generate i
# - A thorough analysis of the data, in addition to the questions mentioned below, should be done.

# **Questions**:
# 1. What is the distribution of mortgage attribute? Are there any noticeable patterns or outliers in the distribution?
# 2. How many customers have credit cards?
# 3. What are the attributes that have a strong correlation with the target attribute (personal loan)?
# 4. How does a customer's interest in purchasing a loan vary with their age?
# 5. How does a customer's interest in purchasing a loan vary with their education?

# **Histogram Plot**

# Histogram for all columns
plt.figure(figsize=(15, 10))   # creates a new figure with given width and height
for i, col in enumerate(loan_data.columns):   #Starts a loop that iterates through each column
  plt.subplot(5, 3, i+1)  # creates a subplot within the figure
  sns.histplot(loan_data[col], kde=True)   # creates histograms of the data in the df[col], kde adds kernel density estimate
  plt.title(f'Distribution of {col}')  # sets the title of the plot
plt.tight_layout()    # Prevent labels from being cut off
plt.show()  #display the plot

# **Observation from Histogram:**
# 1. Mortgage, data is heavily rightly skewed. which implies that most of the customer have either small mortgage or no mo
# 2. Income, data is rightly skewed.
# *   Majority of the data point are concentrated on the left side, representing lower income level
# *   Fewer customer have slightly higer income
# 3. CCAvg, data is rightly skewed. Most of the customer have lower average credit card spending, while a smaller number o
# 4. Personal loan, There are far more customer who doesnot accept personal loan compared to those who did.
# 5. Securities Account, There are far more customer who doesnot choose securities account only a small portion on custome
# 6. CD_Account, A relatively small portion of customer have a CD account with bank
# 7. Online, There is awarness among customer regarding online banking that is the reason why there is more customer optin

# **BOX-PLOT**

#Boxplot for all columns
plt.figure(figsize=(15, 10))   # creates a new figure with given width and height
for i, col in enumerate(loan_data.columns):    #Starts a loop that iterates through each column
  plt.subplot(5, 3, i+1)    # creates a subplot within the figure
  sns.boxplot(loan_data[col])     # creates boxplot of the data in the df[col]
  plt.title(f'Distribution of {col}')   # sets the title of the plot
plt.tight_layout()    # Prevent labels from being cut off
plt.show()    #display the plot

# **Observation from Boxplot:**
# 1. Mortgage, shows huge no of outliers, which indicates that there are some customers who have very high mortgage value 
# 2. Income also have some outliers, which indicates that there might be some customer who are having higer income value
# 3. CCAvg also have some outliers, which indicates that there might be some customer who are having higher credit card sp

# **HEAT-MAP**

#Bivariate Analysis using Heat Map
plt.figure(figsize=(15, 10))    # creates a new figure with given width and height
sns.heatmap(loan_data.corr(), annot=True, cmap='coolwarm')  #create heatmap
plt.show()  #display plot

# **Observation from HeatMap:**
# 1. There is a strong positive correlation between Age and Experience.
# 2. There is a positive correlation between Income and CCAvg.
# 3. There is a positive correlation between Income and Personal loan
# 4. There is a positive correlation between Personal loan and CCAvg
# 5. There is a weak positive correleation between Personal loan and CD_Account,  CD_Account and securities_Account & CD_A
# 6. There are No correleation between Age and ID,  Experience and ID, ZIP code and age and so on.

# **Question 1**:
# What is the distribution of mortgage attribute? Are there any noticeable patterns or outliers in the distribution?
# **Answer 1**:
# As per **histogram**
# *    mortage distribution is heavily Right skewed, showing that most of the customer have either no mortage or very smal
# *   There is a significant concentartion of customer with zero mortgage value.
# As per **Boxplot**
# *    there are numerous outliers, showing customer with very high mortgage value. These outliers might needs further inv
# .

# **Question no 2**:
# How many customers have credit cards?

Creditcard_user = loan_data['CreditCard'].sum() # get sum of credit card users
print(f"Number of customers with credit cards: {Creditcard_user}")

# **Answer 2**:
# There are a total of 1470 customer who are having credit cards

# **Question 3**:
# What are the attributes that have a strong correlation with the target attribute (personal loan)?

# **Answer 3**:
# Based on the above heatmap below is the findings
# 1.  **Strong positive correlation** of personal loan is with
# *   Income (0.5)
# *   CCAvg (0.37)
# *   CD Account (0.32)
# 2.  **Moderate positive correlation** of personal loan is with
# *   Education, Mortgage
# *   Securities_Account
# 3. **Weak positive correlation** of personal loan is with
# *   Family
# *   Online
# *   Credit card
# 4. **No correlation** of personal loan is with
# *   Age
# *   Experience
# *   ZIPCode
# *   ID

# **Question 4**:
# How does a customer's interest in purchasing a loan vary with their age?

plt.figure(figsize=(15, 10))  # creates a new figure with given width and height
sns.countplot(x='Age', hue='Personal_Loan', data=loan_data)  #create countplot (Age is on X-axis, hue: bars should be colored based on personal loan)
plt.title('Personal Loan vs. Age')   #Sets the title of the plot
plt.xticks(rotation=90, ha='right', fontsize=4)   # Rotate and adjust font size
plt.xlabel('Personal Loan (0: No, 1: Yes)')  #Sets the label for the x-axis.
plt.ylabel('Age')   #Sets the label for the y-axis.
plt.show()    #This displays the plot.

# **Answer 4**:
# Based on the above countplot graph, we can conclude the following:
# 1. Individuals with lower age are less inclined towards personal loans.
# 2. Older individuals are also less inclined towards personal loans.
# 3. Individuals in the middle age group show some inclination towards personal loans, but no specific patterns are eviden
# 4. There are fluctuations in loan uptake among individuals in the middle age group.
# Therefore, it can be concluded that age alone does not significantly influence personal loan uptake. There might be othe

# **Question 5**:
# How does a customer's interest in purchasing a loan vary with their education?

plt.figure(figsize=(8, 6))  # creates a new figure with given width and height
sns.countplot(x='Education', hue='Personal_Loan', data=loan_data)  #create countplot (Education is on X-axis, hue: bars should be colored based on personal loan)
plt.title('Personal Loan vs. Education')   #Sets the title of the plot
plt.xlabel('Education Level (1: Undergrad, 2: Graduate, 3: Advanced/Professional)')  #Sets the label for the x-axis.
plt.ylabel('Count')   #Sets the label for the y-axis.
plt.show()   #This displays the plot.

# **Answer 5**:
# Based on the countplot graph, we can draw the following conclusions:
# 1. Undergraduate category: Fewer people (around 50) opt for personal loans.
# 2. Graduate category: A slightly higher number of people than undergraduates opt for personal loans, with the count fall
# 3. Advanced/Professional category: Slightly more people than both undergraduates and graduates opt for personal loans, w
# This suggests a positive correlation between higher education levels and the likelihood of opting for a personal loan.
# The trend in loan uptake can be summarized as follows:
# Undergraduate < Graduate < Advanced/Professional

# Data Preprocessing

# * Missing value treatment
# * Feature engineering (if needed)
# * Outlier detection and treatment (if needed)
# * Preparing data for modeling
# * Any other preprocessing steps (if needed)

# Question:
# **Missing value Treatment**

#Missing value treatment
loan_data.isnull().sum()  #sum of null values per column

# **Observation:**
# Based on the output of the method, the data frame does not contain any missing values. The dataset is complete, with no 

# **Feature engineering (if needed)**

# Create Total_Assets feature
loan_data['Total_Assets'] = loan_data['Securities_Account'] + loan_data['CD_Account']
print("Total number of asset accounts customer has with bank", loan_data['Total_Assets'].sum())

# Create an Income_by_Education interaction term
loan_data['Income_by_Education'] = loan_data['Income'] * loan_data['Education']
print("Effect of income on Education", loan_data['Income_by_Education'].sum())


# **Observation:**
# Here are the details based on the provided information:
# 1. Total Assets: Customers have a total of 824 asset accounts with the bank.
# 2. Effect on Income by Education: The effect of income on education is quantified as 657,603.
# These details can provide valuable insights into the bank's customer base and their financial behaviors.

loan_data.head(5)

# **Observation:**
# Total column is now increased from 14 to 16 as two additional column gets added.
# 1. Total_Assets
# 2. Income_by_Education

# **Question :**
# **Outlier detection and treatment (if needed)**

#Outliers detection in Mortgage
Q1 = loan_data['Mortgage'].quantile(0.25) #calculates first quartile Q1 which is 25% of data
Q3 = loan_data['Mortgage'].quantile(0.75) #calculates third quartile Q3 which is 75% of data
IQR = Q3 - Q1  #Calculate IQR
upper_bound = Q3 + 1.5 * IQR #calculates upper bound for outlier detection
lower_bound = Q1 - 1.5 * IQR #calculates lower bound for outlier detection
outliers = loan_data[(loan_data['Mortgage'] < lower_bound) | (loan_data['Mortgage'] > upper_bound)] #identify outliers
print("Number of outliers in Mortgage:", len(outliers)) #print outliers

# **Observation:**
# Total number of outliers present in Mortgage is 291

#Outliers detection in Income
Q1 = loan_data['Income'].quantile(0.25)  #calculates first quartile Q1 which is 25% of data
Q3 = loan_data['Income'].quantile(0.75)  #calculates third quartile Q3 which is 75% of data
IQR = Q3 - Q1  #Calculate IQR
upper_bound1 = Q3 + 1.5 * IQR  #calculates upper bound for outlier detection
lower_bound1 = Q1 - 1.5 * IQR  #calculates lower bound for outlier detection
outliers1 = loan_data[(loan_data['Income'] < lower_bound1) | (loan_data['Income'] > upper_bound1)]  #identify outliers
print("Number of outliers in Income:", len(outliers1))  #print outliers

# **Observation:**
# Total number of outliers present in Income is 96

#Outliers detection in CCAvg
Q1 = loan_data['CCAvg'].quantile(0.25)  #calculates first quartile Q1 which is 25% of data
Q3 = loan_data['CCAvg'].quantile(0.75)  #calculates third quartile Q3 which is 75% of data
IQR = Q3 - Q1   #Calculate IQR
upper_bound2 = Q3 + 1.5 * IQR   #calculates upper bound for outlier detection
lower_bound2 = Q1 - 1.5 * IQR   #calculates lower bound for outlier detection
outliers2 = loan_data[(loan_data['CCAvg'] < lower_bound2) | (loan_data['CCAvg'] > upper_bound2)]  #identify outliers
print("Number of outliers in CCAvg:", len(outliers2))  #print outliers

# **Observation:**
# Total number of outliers present in CCAvg is 324

# **Outliers Treatment**

#Outliers treatment incase of Mortgage
loan_data['Mortgage'] = np.where(loan_data['Mortgage'] > upper_bound, upper_bound, loan_data['Mortgage'])
print("Number of outliers in Mortgage:", len(loan_data[(loan_data['Mortgage'] < lower_bound) | (loan_data['Mortgage'] > upper_bound)]))

#outliers treatment incase of Income
loan_data['Income'] = np.where(loan_data['Income'] > upper_bound1, upper_bound1, loan_data['Income'])
print("Number of outliers in Income:", len(loan_data[(loan_data['Income'] < lower_bound1) | (loan_data['Income'] > upper_bound1)]))

#Outliers treatment incase of CCAvg
loan_data['CCAvg'] = np.where(loan_data['CCAvg'] > upper_bound2, upper_bound2, loan_data['CCAvg'])
print("Number of outliers in CCAvg:", len(loan_data[(loan_data['CCAvg'] < lower_bound2) | (loan_data['CCAvg'] > upper_bound2)]))


# **Observation:**
# After applying outlier treatments, there are no outliers remaining in the Mortgage, Income, and CCAvg data. This ensures

# **Question:**
# Preparing data for modeling

loan_data.columns


data_dummies = pd.get_dummies(loan_data, columns=['Education' ], prefix=['Education']) #perform one-hot encoding on the 'Education' column of the loan_data DataFrame.

#Label Encoding
if 'data_dummies' in loan_data.columns:  #check if data_dummies, exists in loan_data df.
  le = LabelEncoder()  #instance of a labelEncoder class is created and assigned to a variable le.
  loan_data['data_dummies'] = le.fit_transform(loan_data['data_dummies']) #find all unique categories and replace with there corresponding numerical label

#Scaling Numerical feature
scaler = StandardScaler()  #instance of a StandardScaler class is created and assigned to a variable scaler.
numerical_features = ['Age', 'Experience', 'Income', 'Family','CCAvg', 'Mortgage', 'Total_Assets', 'Income_by_Education']  #List of column name representing numerical feature to be scaled
loan_data[numerical_features] = scaler.fit_transform(loan_data[numerical_features]) #Applies standardization using fit_transform

#Splitting data
X = loan_data.drop('Personal_Loan', axis=1)  # Features
y = loan_data['Personal_Loan']  # Target variable
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) #Split data using train_test_split function
print('Shape of Train dataset is :"', X_train.shape)  #print shape of train data
print('Shape of Test dataset is :', X_test.shape)   #print shape of train data

# **Observation:**
# To prepare the model, we are dividing the data into two sets: one for training the machine learning model and the other 
# This approach ensures that the model is trained on a substantial portion of the data while still allowing for a robust e

# Model Building

# Model Evaluation Criterion

# * **Business Goal:**
# The primary goal is to identify potential customers with a higher probability of purchasing a personal loan. Therefore, 
# As per the objectives, below are the metrices which are relevant.
# 1. Accuracy (measure overall correctness of the model)
# 2. Precision (predicting a customer will accept a loan when they actually won't).
# 3. Recall (predicting a customer won't accept a loan when they actually will)
# 4. f1-score (providing a balanced measure of the model's performance.)
# As our goal is to identify potential customer, so Recall is crucial for us
# Recall: High recall means fewer potential customers are missed, capturing the majority of those interested

# Model Building

dtree1 = DecisionTreeClassifier() #create Decision Tree Classifier object
dtree1.fit(X_train, y_train) #fit method used to train model using training data

def model_performance_classification(model, predictors, target):  #define function and its input
    """
    Function to compute and print the classification model performance metrics.

    Args:
        model: Trained classification model.
        predictors: Dataframe or array containing the features.
        target: Dataframe or array containing the target variable.

    Returns:
        Dictionary: A dictionary containing the performance metrics.
    """

    # Predicting using the independent variables
    pred = model.predict(predictors)

    acc = accuracy_score(target, pred)  # to compute Accuracy
    recall = recall_score(target, pred)  # to compute Recall
    precision = precision_score(target, pred)  # to compute Precision
    f1 = f1_score(target, pred)  # to compute F1-score

    # creating a dataframe of metrics
    df_perf = pd.DataFrame(
        {
            "Accuracy": acc,
            "Recall": recall,
            "Precision": precision,
            "F1": f1,
        },
        index=[0],
    )

    return df_perf  #returns the df_perf DataFrame containing the model's performance metrics

def plot_confusion_matrix(model, predictors, target):  #define function
    """
    Function to plot the confusion matrix.

    Args:
        model: Trained classification model.
        predictors: Dataframe or array containing the features.
        target: Dataframe or array containing the target variable.
    """
    # Predicting using the independent variables
    y_pred = model.predict(predictors)

    # Creating the confusion matrix
    cm = confusion_matrix(target, y_pred)

    # Define labels using np.array (Corrected)
    labels = np.asarray(
        [

        ["{0:0.0f}".format(item) + "\n{0:.2%}".format(item / cm.flatten().sum())]
          for item in cm.flatten()
        ]
    ).reshape(2, 2)

    # Plotting the confusion matrix
    plt.figure(figsize=(10, 7))  #create a figure for the plot with specific size

    sns.heatmap(cm, annot=labels, fmt="", cmap="YlGnBu") #create visualization of the confusion matrix.
    plt.ylabel("True label")  #Add label on y-axis
    plt.xlabel("Predicted label") #Add label on X-axis
    plt.title("Confusion Matrix") #Add title
    plt.show() #Display the plot


from sklearn.metrics import confusion_matrix
plot_confusion_matrix(dtree1, X_train, y_train)  #plot confusion matrix for dtree1 on train data


# **Observation:**
# As per the above confusion matrix we can conclude that:
# 1. False Positive & False Negative is 0
# 2. True Negative is 90.77%
# 3. True Positive is 9.23%

dtree1_model_train_perf = model_performance_classification(dtree1, X_train, y_train) #Evaluate performance of a Decision tree on training data
print("Model performance on Train data:")
dtree1_model_train_perf

# **Observation:**
# Based on the performance of dtree1 on the training dataset, we can conclude that the model is overfitting. This indicate

plot_confusion_matrix(dtree1, X_test, y_test) #plot confusion matrix for dtree1 on test data

# **Observation:**
# As per the confusion matrix drawn from the testing data:
# The percentage of instances incorrectly predicted as positive (False Positive) is low.
# The percentage of instances incorrectly predicted as negative (False Negative) is very low.
# The majority of instances were correctly predicted as negative (True Negative).
# A notable portion of instances were correctly predicted as positive (True Positive).

dtree1_model_test_perf1 = model_performance_classification(dtree1, X_test, y_test) #Evaluate performance of a Decision tree on test data
print("Model performance on Test data:")
dtree1_model_test_perf1

# **Observation:**
# Based on the performance of dtree1 on the testing dataset, we can draw the following conclusions:
# These metrics indicate that the model performs well on the testing dataset.
# From both the confusion matrix we can conclude that, there is a difference between training and test recall score which 
# To address this issue, we can consider techniques such as:
# Pruning the decision tree to remove unnecessary nodes and reduce complexity

# **Decision Tree visualization**

from sklearn import tree  #mports the tree module from the sklearn library
feature_names = list(X_train.columns) #extracts the names of the features used to train the decision tree model
plt.figure(figsize=(20, 20)) #creates a new figure
output = tree.plot_tree(     #generate a visual representation of the decision tree mode
    dtree1,                 #decision tree classifier model
    feature_names=X.columns,  #list offeature name in dataset
    filled=True,              #fill the nodes with color based on class
    fontsize = 7,             #font size of the node text
    node_ids = False,        #donot show Id of ecah node
    class_names = None,      #whether or not to display class name
    )

#add arrows to the decision tree
for o in output:    #enhance the appearance of the arrows
  arrow = o.arrow_patch
  if arrow is not None:
    arrow.set_edgecolor("black")
    arrow.set_linewidth(1)

plt.show()  #display the tree

# **Observation:**
# A very complex decision tree is getting displayed. If we see the last leaf node we can see that sample is 1 which means 

#visualize the structure of a decision tree in text format
print(
    tree.export_text(
        dtree1,
        feature_names=list(X_train.columns),
        show_weights=True,
        )
)

# **Observation:**
# Visual representation of the tree structure is dispalyed.first split happend at Income_by_Education <= 1.25 and simultan

# Model Performance Improvement

# **Pre-Pruning Technique**

#Decision Tree Pre-Pruning
max_depth_values = np.arange(2, 11, 2) #Defines a range of values for the maximum depth of the tree
max_leaf_nodes_values = np.arange(10, 41, 10) #Defines a range of values for the maximum number of leaf nodes
min_samples_split_values = np.arange(10, 41, 10) #Defines a range of values for the minimum number of samples required to split an internal node

#initializing variables
best_estimator_ = None  #store the best-performing decision tree model
best_score_difference = float('inf') #track the difference between the model's performance on training and test data

#iterating through all possible combination of pre-pruning parameter
for max_depth in max_depth_values:
    for max_leaf_nodes in max_leaf_nodes_values:
        for min_samples_split in min_samples_split_values:
          estimator = DecisionTreeClassifier(
              max_depth=max_depth,
              max_leaf_nodes=max_leaf_nodes,
              min_samples_split=min_samples_split,
              random_state=42
          )
          estimator.fit(X_train, y_train)
          y_pred_test = estimator.predict(X_test) #prediction are made in test data
          y_pred_train = estimator.predict(X_train) #prediction are made on train data

          train_recall = recall_score(y_train, y_pred_train) #f1-score calculated on train data
          test_recall = recall_score(y_test, y_pred_test)  #f1 score calculated on test data

          score_difference = abs(train_recall - test_recall)   #score difference between training and test data

          #selecting the best model
          if score_difference < best_score_difference:
            best_score_difference = score_difference
            best_estimator_ = estimator

#creating an instance of best model
dtree2 = best_estimator_
#fitting best model on training data
dtree2.fit(X_train, y_train)

plot_confusion_matrix(dtree2, X_train, y_train) #plot confusion matrix on training data

dtree2_model_train_perf = model_performance_classification(dtree2, X_train, y_train) #model performance on training data
print("Model performance on Train data:")
dtree2_model_train_perf

# **Observation:**
# After applying pre-pruning to the training data, we observe the following performance metrics:
# Accuracy: 0.98
# Recall: 0.89
# Precision: 0.96
# F1-Score: 0.92

plot_confusion_matrix(dtree2, X_test, y_test)  #plot confusion matrix on testing data

dtree2_model_test_perf1 = model_performance_classification(dtree2, X_test, y_test) #model performance calculation on training data
print("Model performance on Test data:")
dtree2_model_test_perf1

# **Observation:**
# Performance Metrics After Pre-Pruning:
# Accuracy: 0.98
# Recall: 0.89
# Precision: 0.94
# F1-Score: 0.91

# **Overall insights after pre-pruning on Train & Test data**
# After pre-pruning the data, we observe that the performance metrics on both the training and test datasets are almost si
# Key Metrics:
# Training Accuracy: 0.98
# Test Accuracy: 0.98
# Training Recall: 0.89
# Test Recall: 0.89
# Training Precision: 0.96
# Test Precision: 0.94
# Training F1-Score: 0.92
# Test F1-Score: 0.91

#Visualizing decision tree
feature_names = list(X_train.columns) # extracts the names of the features used in the decision tree model and stores them in the feature_names variable
plt.figure(figsize=(20, 20))  #creates a new figure
output = tree.plot_tree(   #generate a visual representation of the decision tree mode
    dtree2,        #decision tree classifier model
    feature_names=X.columns, #list of feature name in dataset
    filled=True,          #fill the nodes with color based on class
    fontsize = 7,        #font size of the node text
    node_ids = False,    #donot show Id of ecah node
    class_names = None,   #whether or not to display class name
    )

#iterates through the elements of the output
for o in output:          #enhance the appearance of the arrows
  arrow = o.arrow_patch
  if arrow is not None:
    arrow.set_edgecolor("black")
    arrow.set_linewidth(1)

plt.show()  #display the decision tree

# **Observation:**
# Decision tree is displayed after pre-pruning the node. This time it look less time to display the result. This tree is l

#visualize the structure of a pre-prune tree
print(
    tree.export_text(
        dtree2,
        feature_names=list(X_train.columns),
        show_weights=True,
        )
)

# **Observation:**
# Structure of a pre-pruned tree is dispalyed .

# **Post-Pruning Technique**

#Post-pruning technique
clf = DecisionTreeClassifier(random_state=42) #create instance of Decisiontreeclassifier
path = clf.cost_complexity_pruning_path(X_train, y_train) #compute cost complexity pruning path for the model using training data
ccp_alphas = path.ccp_alphas #stores a sequence of values called "effective alphas"
impurities = path.impurities #extracts a sequence of impurity values

pd.DataFrame(path) #visualizing or inspecting the pruning

# **Observation:**
# Displays ccp_alphas and impurities

fig, ax = plt.subplots(figsize=(10, 10)) #create a figure

#plot total impurities vs effective alpha, excluding the last value
#using markers at each data points and connecting them with steps
ax.plot(ccp_alphas[:-1], impurities[:-1], marker='o', drawstyle="steps-post")
ax.set_xlabel("effective alpha") #set X-axis label
ax.set_ylabel("total impurity of leaves") #set Y-axis label
ax.set_title("Total Impurity vs effective alpha for training set") #set title of the plot

#Import GridSearchCV
from sklearn.model_selection import GridSearchCV

# Cross-validation to find the best ccp_alpha
param_grid = {'ccp_alpha': ccp_alphas}  #Create a dict called param_grid
grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5) #trying different parameter combination and selecting the best
grid_search.fit(X_train, y_train) #train decision tree with different ccp_alpha on training data


best_alpha = grid_search.best_params_['ccp_alpha'] #extract optimal ccp_alpha from GridSearchCV
print("Best ccp_alpha:", best_alpha) #print ccp_alpha



# **Observation:**
# Best ccp_alpha is 0.0015

# Train the final model with the best ccp_alpha
dtree3 = DecisionTreeClassifier(random_state=42, ccp_alpha=best_alpha)
dtree3.fit(X_train, y_train)

# Evaluate the model
train_pred = dtree3.predict(X_train) #prediction made on train data
test_pred = dtree3.predict(X_test)  #prediction made on test data

train_recall = recall_score(y_train, train_pred, average='macro') #calculate recall score
test_recall = recall_score(y_test, test_pred, average='macro') #calculate recall score

print("Training Recall:", train_recall) #printing recall_score on training data
print("Test Recall:", test_recall)  #printing recall_score on test data

# **Observation:**
# Recall score on training data after post pruning is 0.917
# Recall score on test data after post pruning is 0.915

# Plot confusion matrix
plot_confusion_matrix(dtree3, X_train, y_train)  #plot confusion matrix on train data
plt.show()

dtree3_model_train_perf = model_performance_classification(dtree3, X_train, y_train) #performing model performance on train data
print("Model performance on Train data:")
dtree3_model_train_perf

# **Observation:**
# AFter post-pruning below are the metrics on Train data
# Accuracy : 0.98
# Rcall : 0.83
# Precision: 0.95
# F1 : 0.89

plot_confusion_matrix(dtree3, X_test, y_test)   #plot confusion matrix on test data
plt.show()

dtree3_model_test_perf1 = model_performance_classification(dtree3, X_test, y_test) #model performance on test data
print("Model performance on Test data:")
dtree3_model_test_perf1

# **Observation:**
# After post-pruning below are the metrics
# Accuracy: 0.97
# Recall: 0.83
# Precision: 0.96
# F1: 0.89

# After applying post-pruning to the data, the performance metrics on both the training and test datasets show minimal var
# Train _Accuracy : 0.98
# Train_Rcall : 0.83
# Train_Precision: 0.95
# Train_F1 : 0.89
# Test_Accuracy: 0.97
# Test_Recall: 0.83
# Test_Precision: 0.96
# Test_F1: 0.89

# Visualize the decision tree
from sklearn.tree import DecisionTreeClassifier #Libraries to build decision tree classifier.
from sklearn.tree import plot_tree #(Plot_tree) visualize a decision tree

#plotting the decision tree
output = plot_tree(  #generate a visual representation of the decision tree mode
    dtree3,    #decision tree classifier model
    feature_names= feature_names,  #list offeature name in dataset
    filled=True,     #fill the nodes with color based on class
    fontsize = 7,    #font size of the node text
    node_ids = False,   #donot show Id of ecah node
    class_names = None,  #whether or not to display class name
    )

#add arrows to the decision tree
for o in output:    #enhance the appearance of the arrows
  arrow = o.arrow_patch
  if arrow is not None:
    arrow.set_edgecolor("black")
    arrow.set_linewidth(1)

plt.show()  #display the tree

# **Observation:**
# Decision tree after post-pruning is displayed. It doesnot take much time. Also the structure of the tree is not that muc

#visualize the structure of a post-prune tree
from sklearn import tree  # Imports the tree module from the sklearn library

#visualize the structure of a post-prune tree
print(
    tree.export_text(   # Calls export_text from the sklearn.tree module
        dtree3,
        feature_names=list(X_train.columns),
        show_weights=True,
    )
)

# **Observation:**
# Structure of the post prune tree is dispalyed in textual form

# Model Performance Comparison and Final Model Selection

#Model performace comparision on Train data
model_comparision_train = pd.concat([
    dtree1_model_train_perf.T,
    dtree2_model_train_perf.T,
    dtree3_model_train_perf.T,
   ], axis=1)
model_comparision_train.columns = ["Decision Tree (default)",
                                  "Decision Tree (Pre-pruning)",
                                   "Decision Tree (Post-pruning)"
                                  ]
print("Model performance on Train data:")
model_comparision_train

# **Observation:**
# Upon comparing the performance of all three models on the training data, we have reached the following conclusion:
# In the case of both pre-pruning and post-pruning techniques, the metric values are almost similar, with minimal variatio
# The consistency in the metrics across all models demonstrates that the pruning techniques have successfully reduced mode

#Model performace comparision on Test data
model_comparision_test = pd.concat([
    dtree1_model_test_perf1.T,
    dtree2_model_test_perf1.T,
    dtree3_model_test_perf1.T,

   ], axis=1)
model_comparision_test.columns = ["Decision Tree (default)",
                                  "Decision Tree (Pre-pruning)",
                                   "Decision Tree (Post-pruning)"
                                  ]
print("Model performance on Test data:")
model_comparision_test

# **Observation:**
# Upon comparing the performance of all three models on the test data, we have reached the following conclusion:
# In the case of both pre-pruning and post-pruning techniques, the metric values are almost similar, with minimal variatio
# The consistency in the metrics across all models demonstrates that the pruning techniques have successfully reduced mode

#Feature Importance
feature_importance = dtree2.feature_importances_
indices = np.argsort(feature_importance)  #sort the feature
plt.figure(figsize=(10, 10))
plt.title("Feature Importance")
plt.barh(range(len(indices)), feature_importance[indices], align='center')
plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
plt.xlabel('Relative Importance')


# **Observation:**
# From the Feature importance graph we can come to the conclusion that we these are the variables which needs to be looked
# 1. Income by education
# 2. Income
# 3. CCAvg
# 4. Age
# 5. Experience
# 6. CD account
# There are other variable hwich are also playing crucial role.

# Actionable Insights and Business Recommendations

# * What recommedations would you suggest to the bank?
# Actionable Insights:
# **Key Predictors:**
# Income by Education, Income, and CCAvg: These factors are the highest predictors for loan approval. Customers with highe
# **Customer Segmentation:**
# Target High-Income Customers: Focus on customers with high incomes and professional education levels, as they are more l
# **Credit Card Spending:**
# Customers with high credit card spending are likely to have higher purchasing power, making them ideal candidates for lo
# **CD Account Holders:**
# Customers with CD (Certificate of Deposit) accounts should be prioritized for loan offers. These customers are already i
# **Age and Experience:**
# Age and experience have a weak correlation with loan approval, so these factors should not be heavily weighted in the lo
# **Business Recommendations:**
# **Targeted Marketing:**
# Develop targeted marketing campaigns to reach high-income customers, high credit card spenders, and those with advanced/
# **Incentives for CD Account Holders:**
# Offer special benefits or incentives to CD account holders who take out loans. This could include lower interest rates, 
# **Partnerships and Collaborations:**
# Partner with educational institutions and professional organizations to reach potential customers with advanced educatio
# By implementing these insights and recommendations, the bank can improve its loan approval process, target the right cus

# ___
