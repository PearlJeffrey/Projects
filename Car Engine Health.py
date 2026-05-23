import pandas as pd
import numpy as np
pd.set_option('display.max_columns', None)

#Loading the data as Dataframe
data=pd.read_csv("engine_data.csv")

#Exploring the data
print(data.head(10))
print(data.info()) #Column wise non-null counts and DType
print(data.describe()) #For numerical columns
print(data.columns) #For showing the columns
#Evident that they're are no null values

print(data.isnull().sum()) #Print null value count coulmn wise


#Engine Condition 0 and 1, assuming 1 as 'faulty engines'
print("Looking for Sensors values for Faulty Engines")
print(data[data['Engine Condition'] == 1].describe())
print("Looking for Sensors values for Good Engines")
print(data[data['Engine Condition'] == 0].describe())


#Removing outliers
import matplotlib.pyplot as plt
import seaborn as sns

#Creating Box plot to remove outliers
plt.figure(figsize=(12,8))
sns.boxplot(data=data.drop('Engine Condition',axis=1))
plt.title("Box Plot for features")
plt.show()

#Calculating IQR and Lower Bound and Upper Bound
Q1=data.quantile(0.25)
Q3=data.quantile(0.75)
IQR=Q3-Q1
print("IQR for each feature")
print(IQR)

#Define LwB and UpB
LwB=Q1-1.5*IQR
UpB=Q3+1.5*IQR
print("Lower Bound for each feature")
print(LwB)
print("Upper Bound for each feature")
print(UpB)

#Identify Outliers / Removing Outliers
outliers=((data<LwB)|(data>UpB)).sum()#Retruns true for matching conditions
print("Outliers count feature wise:")
print(outliers)
print("Outliers removed data:")
data_cleaned=data[~((data<LwB)|(data>UpB)).any(axis=1)]
print(data_cleaned)


#Checking shapes after removing outliers
print(data.shape)
print(data_cleaned.shape)

