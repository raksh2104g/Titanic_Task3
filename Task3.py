import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# LOAD DATASET
# ==============================

df = pd.read_csv("titanic.csv")

print("========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATA INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# ==============================
# DATA CLEANING
# ==============================

print("\n========== DATA CLEANING ==========")

# Fill missing Age values with Mean
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Fill missing Embarked values with Mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin Column
if "Cabin" in df.columns:
    df.drop("Cabin", axis=1, inplace=True)

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# ==============================
# SURVIVAL BY GENDER
# ==============================

print("\n========== SURVIVAL BY GENDER ==========")

survival_gender = df.groupby("Sex")["Survived"].mean()

print(survival_gender)

plt.figure(figsize=(6,4))
plt.bar(survival_gender.index, survival_gender.values, color=["skyblue","pink"])
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.show()

# ==============================
# SURVIVAL BY PASSENGER CLASS
# ==============================

print("\n========== SURVIVAL BY PASSENGER CLASS ==========")

survival_class = df.groupby("Pclass")["Survived"].mean()

print(survival_class)

plt.figure(figsize=(6,4))
plt.bar(
    survival_class.index.astype(str),
    survival_class.values,
    color="orange"
)

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.show()

# ==============================
# AGE GROUP
# ==============================

bins = [0,12,18,30,50,80]
labels = ["Child","Teen","Young Adult","Adult","Senior"]

df["AgeGroup"] = pd.cut(df["Age"], bins=bins, labels=labels)

print("\n========== SURVIVAL BY AGE GROUP ==========")

age_survival = df.groupby("AgeGroup")["Survived"].mean()

print(age_survival)

plt.figure(figsize=(8,5))
plt.bar(
    age_survival.index.astype(str),
    age_survival.values,
    color="green"
)

plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Survival Rate")
plt.show()

# ==============================
# SURVIVAL BY EMBARKED PORT
# ==============================

print("\n========== SURVIVAL BY EMBARKATION PORT ==========")

embarked_survival = df.groupby("Embarked")["Survived"].mean()

print(embarked_survival)

plt.figure(figsize=(6,4))
plt.bar(
    embarked_survival.index,
    embarked_survival.values,
    color="purple"
)

plt.title("Survival Rate by Embarkation Port")
plt.xlabel("Embarked Port")
plt.ylabel("Survival Rate")
plt.show()

# ==============================
# FAMILY SIZE
# ==============================

print("\n========== SURVIVAL BY FAMILY SIZE ==========")

df["FamilySize"] = df["SibSp"] + df["Parch"]

family_survival = df.groupby("FamilySize")["Survived"].mean()

print(family_survival)

plt.figure(figsize=(8,5))
plt.bar(
    family_survival.index.astype(str),
    family_survival.values,
    color="red"
)

plt.title("Survival Rate by Family Size")
plt.xlabel("Family Size")
plt.ylabel("Survival Rate")
plt.show()

# ==============================
# AGE DISTRIBUTION
# ==============================

print("\n========== AGE DISTRIBUTION ==========")

plt.figure(figsize=(8,5))
plt.hist(df["Age"], bins=20, color="skyblue", edgecolor="black")

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.show()

# ==============================
# CORRELATION HEATMAP
# ==============================

print("\n========== CORRELATION HEATMAP ==========")

plt.figure(figsize=(10,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

# ==============================
# SURVIVAL COUNT
# ==============================

print("\n========== TOTAL SURVIVORS ==========")

plt.figure(figsize=(6,4))

df["Survived"].value_counts().plot(
    kind="bar",
    color=["red","green"]
)

plt.title("Total Survivors")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Count")

plt.show()

# ==============================
# FINAL CONCLUSION
# ==============================

print("\n========== FINAL CONCLUSION ==========")

print("1. Female passengers had a higher survival rate than male passengers.")
print("2. First Class passengers had the highest survival rate.")
print("3. Children and young adults had better survival chances.")
print("4. Small families had better survival rates than very large families.")
print("5. Survival rate differed across embarkation ports.")
print("6. Most passengers were between 20 and 40 years old.")
print("7. Correlation heatmap shows relationships among numerical features.")
print("8. This analysis provides useful insights into the Titanic dataset.")