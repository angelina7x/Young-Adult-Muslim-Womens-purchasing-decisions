# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 20:47:55 2025

@author: Angie
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Sep  9 18:14:35 2025

@author: Angie
"""
#%%
# Final research phase 2
#%%
# 1. Import Libraries
import nltk
nltk.download('punkt')  # For basic tokenisation. Downloads the punkt tokenizer, which is used to split a text into individual words or sentences.
nltk.download('punkt_tab')  # For additional tokenisers. An enhanced tokenizer that handles text with tables better.

import string  # Provides a handy list of punctuation characters and string constants for text cleaning.
import pandas as pd  # Used for loading data (from CSV, Excel), cleaning (handling missing values, filtering), transforming (creating new columns, grouping), and exploring datasets through its DataFrame and Series objects.
import numpy as np  # Provides support for large, multi-dimensional arrays and matrices, along with a vast collection of mathematical functions to operate on these arrays. Pandas is built on top of NumPy.
import matplotlib.pyplot as plt  # The foundational plotting library for creating static, publication-quality visualisations in Python.
import seaborn as sns  # A statistical data visualisation library built on matplotlib that provides a high-level interface for drawing attractive and informative statistical graphics.
import plotly.express as px  # A library for creating interactive visualisations that can be zoomed, panned, and display data on hover.

# Text analysis tools
import re  # Regular expressions library for advanced text pattern matching and manipulation (e.g., finding patterns, removing punctuation, extracting specific phrases).


from nltk.corpus import stopwords  # Provides the list of common stopwords (like "the", "is", "and") to filter out during text analysis.
from nltk.stem import WordNetLemmatizer  # Provides the tool for lemmatization, which is more sophisticated than simple stemming (reducing words to their base form, e.g., "running" -> "run").
from collections import Counter  # A powerful tool for counting hashable objects, extremely useful for text analysis to quickly count word frequencies.
from textblob import TextBlob  # A simple library for common NLP tasks, most notably sentiment analysis (determining if a text is positive, negative, or neutral).
from wordcloud import WordCloud  # Generates visual word clouds where the size of each word represents its frequency or importance in a text.
from nltk.tokenize import word_tokenize  # The function to split text into individual words using NLTK's tokenizer.
from nltk import pos_tag  # Provides Part-of-Speech tagging, which labels words as nouns, verbs, adjectives, etc.

# Ensure stopwords downloaded
nltk.download('stopwords')  # Downloads a list of common words (like "the", "is", "and") that are usually removed from text before analysis as they carry little meaningful information.
nltk.download('wordnet')  # Downloads WordNet, a lexical database used for lemmatization (reducing words to their base or dictionary form, e.g., "running" -> "run").


from scipy.stats import chi2_contingency, f_oneway, pearsonr  # Functions for statistical hypothesis testing: chi2_contingency (for categorical relationships), f_oneway (ANOVA for group means), pearsonr (for linear correlations).
from sklearn.feature_extraction.text import CountVectorizer  # Converts a collection of text documents into a matrix of token counts, essential for machine learning on text data.
from sklearn.decomposition import LatentDirichletAllocation  # A technique for Topic Modeling, used to discover abstract "topics" that occur in a collection of text responses.
from sklearn.cluster import KMeans  # A popular clustering algorithm for grouping similar data points (e.g., customer segmentation based on survey responses).
from sklearn.preprocessing import StandardScaler, LabelEncoder  # Tools for data preprocessing: StandardScaler (standardizes features), LabelEncoder (encodes categorical labels into numerical values).
from sklearn.impute import SimpleImputer  # Provides strategies for filling in missing values in datasets (e.g., using mean, median, or most frequent value).
import warnings  # Used to control warning messages displayed by Python and its libraries.
warnings.filterwarnings('ignore')  # Suppresses warning messages to keep output clean (use with caution as some warnings may be important).
import csv  # The standard library for reading and writing CSV files (often used as backup when pandas is not available or for specific CSV handling needs).

#%%
# 2. Load CSV
#This section loads the Excel data file into a pandas DataFrame
#We keep the original data (df) untouched and work on a copy (df_copy) for analysis
df = pd.read_excel(r"C:\Users\Angie\OneDrive - University of Greenwich\Assignment final\Muslim Women's opinions on Modest Swimwear (1-103) (1).xlsx")
# Keep df as original (never touched), df_copy is where all analysis happens
df_copy = df.copy()
# Preview the first few rows of the data to understand its structure
print(df.head())
#Check the dimensions of the dataset (number of rows and columns)
print(df.shape)
#%%
# 2.0 Drop metadata / irrelevant columns

cols_to_drop = df_copy.columns[0:10]  # indices 0-8
df_copy.drop(cols_to_drop, axis=1, inplace=True)
print("Columns after drop:", df_copy.columns)
#%% 
# 2.1 - Clean Column Names 
print("Original column names:")
for col in df_copy.columns:
    print(f"'{col}'")

# Clean the column names: strip whitespace and replace problematic characters
df_copy.columns = [col.strip().replace('\xa0', ' ').replace('\n', ' ') for col in df_copy.columns]

print("\nCleaned column names:")
for col in df_copy.columns:
    print(f"'{col}'")
#%% 
# 2.1 Re-index columns
# Helpful for mapping back to question numbers later
for i, col in enumerate(df_copy.columns):
    print(f"{i}: {col}")
#%%
print("Before dropping duplicates:")
print(df_copy)

# Drop duplicate rows
df_copy_no_duplicates = df_copy.drop_duplicates()

print("\nAfter dropping duplicates:")
print(df_copy_no_duplicates)
#Initially duplicate exploration was executed and as seen in the console non are deplayed (before and after dropping remains the same)       

print(df.duplicated())
#%%  Section 3 Missingness
#This section has been implemented to allow for efficient mapping of question types.
#Furthermore, it intends to preserve the core value of representation whilst preserving the core
#Fundamentals of data handling strategies that may typically drop missing data, use means or other strategies.
#Due to the methodological landscape, missingness may be handled with 'no opinion' which is typical amongst 
#text based response questions. Or mode for the questions with a low non response rate. This way
#We will not skew the data or improperly handle it.

#Note going forth for outputs in the console we will use the print("-" *no.) function for readibility
#for those who may have specific learning difficulties impeding their ability beyond their control  
#as it seperates KEY INFORMATION OUTPUTS from SUPLEMENTARY TITLES for context.All use of this has been
#commented throughout the notebook.
# Note: This approach aligns with best practices for survey data analysis where
# missingness often carries meaningful information rather than representing random absence

# 3. Define Questions by their question Types

# Question_type_map based on survey structure
question_type_map = {
    # Demographics
    5: "single",   # Age group
    6: "multi",    # Ethnic/cultural background
    7: "ordinal",  # Religious observance
    8: "ordinal",  # Income
    
    # Purchasing behaviour
    9: "single",
    10: "single",
    11: "multi",
    12: "single",
    13: "single",   # Size
    
    # Experience & Fit - Q14 sub-items are all Likert
    14: "likert",  # Q14: How well does current modest swimwear meet your needs?
    15: "single",
    16: "multi",
    17: "text",
    18: "multi",
    19: "single",
    20: "single",
    21: "single",
    22: "multi",
    23: "text",
    24: "single",
    25: "text",
    26: "ordinal",  # Purchase frequency
    27: "ordinal",  # Wear frequency
    28: "text",
    29: "ordinal",  # Returns policy (for both modest swimwear and everyday wear)
    30: "text",
    31: "text",
    32: "single",
    33: "single",
    34: "text",
    35: "single",
    36: "text",
    37: "text",
    38: "multi",
    39: "single",
    40: "text",
    41: "single",
    42: "text"
}

# 3.1 Create a Table to Verify Assignment

# Map column indices to question numbers
q_nums = []
for i in range(len(df.columns)):
    if i < 9:  # Indices 0-8: Q5 to Q13
        q_num = i + 5
    elif i < 17:  # Indices 9-16: Q14 sub-items
        q_num = 14
    else:  # Indices 17-45: Q15 to Q42
        # Mapping for indices beyond 16
        post_14_map = {
            17: 15, 18: 16, 19: 17, 20: 18, 21: 19, 22: 20, 23: 21, 24: 22, 25: 23,
            26: 24, 27: 25, 28: 26, 29: 27, 30: 28, 31: 29, 32: 29, 33: 30, 34: 31,
            35: 32, 36: 33, 37: 34, 38: 35, 39: 36, 40: 37, 41: 38, 42: 39, 43: 40,
            44: 41, 45: 42
        }
        q_num = post_14_map.get(i, 999)  # Use 999 for unmatched indices
    q_nums.append(q_num)

qt_list = []
for i, col in enumerate(df.columns):
    q_num = q_nums[i]
    q_type = question_type_map.get(q_num, "unspecified")
    qt_list.append([q_num, col, q_type])

# Convert to DataFrame for printing and inspection
qt_df = pd.DataFrame(qt_list, columns=["Question_Number", "Column_Name", "Question_Type"])

# Print full table
print(qt_df.to_string(index=False))

qt_df.to_csv("question_type_mapping.csv", index=False)

# 3.2 - Inspect the raw data structure
print("Dataset shape:", df_copy.shape)
print("\nFirst 5 rows:")
print(df_copy.head())
print("\nColumn names:")
print(df_copy.columns.tolist())
print("\nBasic info:")
print(df_copy.info())

#%%
# 3.3 Print missing value percentages
missing_percentage = (df_copy.isnull().sum() / len(df_copy)) * 100
missing_percentage = missing_percentage[missing_percentage > 0].sort_values(ascending=False)
print("Columns with missing values and their percentage:")
print(missing_percentage)

#%%
# 3.4 - analysee missingness and make informed decisions about imputation

# Set thresholds for different handling strategies
LOW_MISSING_THRESHOLD = 5  # For low missingness, we can impute 
#Note For single/ordinal questions with ≤5% missingness, use mode imputation to preserve sample size
# while minimizing potential bias (missingness is likely random at this low level)
MODERATE_MISSING_THRESHOLD = 20  # For moderate missingness, we need to be cautious as this may skew data
HIGH_MISSING_THRESHOLD = 30  # For high missingness, we should not impute

# categorise columns by missingness percentage
low_missing_cols = []
moderate_missing_cols = []
high_missing_cols = []

for col in df_copy.columns:
    if df_copy[col].isnull().sum() > 0:
        missing_pct = (df_copy[col].isnull().sum() / len(df_copy)) * 100
        if missing_pct <= LOW_MISSING_THRESHOLD:
            low_missing_cols.append(col)
        elif missing_pct <= MODERATE_MISSING_THRESHOLD:
            moderate_missing_cols.append(col)
        else:
            high_missing_cols.append(col)

print(f"\nColumns with low missingness (<={LOW_MISSING_THRESHOLD}%): {low_missing_cols}")
print(f"Columns with moderate missingness ({LOW_MISSING_THRESHOLD}-{MODERATE_MISSING_THRESHOLD}%): {moderate_missing_cols}")
print(f"Columns with high missingness (>{MODERATE_MISSING_THRESHOLD}%): {high_missing_cols}")


#%%
# 3.3 - Implement tiered missing data strategy

# For demographic variables, create missingness indicators
demographic_cols = [
    'What is your age group?',
    'How would you describe your ethnic or cultural background?(Select all which apply)',
    'How would you describe your level of religious observance?',
    'What is your approximate monthly personal income (after tax)?'
]

# Create missingness indicators for demographic variables
for col in demographic_cols:
    if col in df_copy.columns:
        df_copy[f'{col}_missing'] = df_copy[col].isnull().astype(int)
        print(f"Created missingness indicator for {col}")

# For religious observance and income, fill with 'Prefer not to say' as these are valid responses
religious_col = 'How would you describe your level of religious observance?'
income_col = 'What is your approximate monthly personal income (after tax)?'
df_copy[religious_col] = df_copy[religious_col].fillna('Prefer not to say')
df_copy[income_col] = df_copy[income_col].fillna('Prefer not to say')

# Text questions (open response) are left with missing values as they represent "no opinion" or "not applicable"
# This preserves the analytical meaning of non-response for qualitative analysis
# This includes all questions with high missingness (>20%) and text/multi-choice questions


for col in high_missing_cols:
    missing_pct = (df_copy[col].isnull().sum() / len(df_copy)) * 100
    print(f"     - {col}: {missing_pct:.1f}% missing")

print("\n3. Behavioral questions with low missingness:")
print("   - For single/ordinal questions with ≤5% missingness, missing values imputed with mode")
for col in low_missing_cols:
    q_num = q_nums[df_copy.columns.get_loc(col)]
    q_type = question_type_map.get(q_num, "unspecified")
    if q_type in ["single", "ordinal"]:
        mode_value = df_copy[col].mode()[0]
        df_copy[col].fillna(mode_value, inplace=True)
        missing_pct = (df_copy[col].isnull().sum() / len(df_copy)) * 100
        print(f"     - {col}: imputed with mode '{mode_value}' (now {missing_pct:.1f}% missing)")

print("\n4. Multi-choice questions:")
print("   - Missing values preserved as they indicate no options were selected")

print("\n" + "-"*60)
print("MISSINGNESS ANALYSIS COMPLETE")
print("-"*60)

# Final check of missing values
final_missing = (df_copy.isnull().sum() / len(df_copy)) * 100
final_missing = final_missing[final_missing > 0].sort_values(ascending=False)
print("\nRemaining missing values after implementation:")
print(final_missing)
#%%
# 3.5 - Re-map the 'question_type_map' to actual column names for easier reference
column_type_map = {}
for i, col_name in enumerate(df_copy.columns):
    q_num = q_nums[i]
    column_type_map[col_name] = question_type_map.get(q_num, 'unknown')

# Create a DataFrame for this mapping
col_mapping_df = pd.DataFrame(list(column_type_map.items()), columns=['Column_Name', 'Question_Type'])
print(col_mapping_df)

#%%
# 3.6 - Comprehensive missingness analysis 
print("\n" + "-"*50)
print("COMPREHENSIVE MISSINGNESS ANALYSIS")
print("="*50)

# Identify columns with high missingness (>20%)
high_missing_threshold = 20
high_missing_cols = missing_percentage[missing_percentage > high_missing_threshold].index.tolist()
print(f"\nColumns with high missingness (> {high_missing_threshold}%):")
for col in high_missing_cols:
    print(f"  - {col}: {missing_percentage[col]:.1f}% missing")

# Document missingness in text questions
text_columns = [col for col, q_type in column_type_map.items() if q_type == 'text']
print(f"\nText response questions with missing values:")
for col in text_columns:
    missing_count = df_copy[col].isnull().sum()
    if missing_count > 0:
        print(f"  {col}: {missing_count} missing values ({(missing_count/len(df_copy))*100:.1f}%)")




#%% 3.7
#Based on previous section we will hadnles the missigness to adhere to the preservation and representation principles that are at the core of this study
# List of text questions with high missingness
high_missing_text_questions = [
    'Are there any improvements/ comments/ recommendations that you would like to offer about modest swimwear yet to be addressed?',
    'Do you feel people try to speak on your lived experience as a Muslim woman? For example your modesty. If yes, how?',
    'In short, how can brands improve their sizing options.',
    'How does this affect your purchasing',
    'How can brands or researchers involve people like you more in shaping modest swimwear?',
    'Have you felt excluded or misrepresented by how modest swimwear is advertised?',
    'Why/why not?',
    'In reference to the previous question. Why did you select these options?'
]

# For these questions, we will the keep missing values as NaN

print("Handling high missingness text questions:")
for col in high_missing_text_questions:
    if col in df_copy.columns:
        missing_count = df_copy[col].isnull().sum()
        total_count = len(df_copy)
        print(f"- {col}: {missing_count}/{total_count} missing ({missing_count/total_count*100:.1f}%)")
        # These will remain as NaN - we'll analysee only the responses we have
        
# Handle demographic missingness
# Checking if we need to impute strategy or keep as is
demographic_cols = ['What is your age group?', 
                   'How would you describe your ethnic or cultural background?(Select all which apply)']

for col in demographic_cols:
    if col in df_copy.columns:
        missing_count = df_copy[col].isnull().sum()
        if missing_count > 0:
            print(f"{col} has {missing_count} missing values")
            # For demographics, we might want to impute with mode or keep as separate category
            # Impute with mode
            mode_value = df_copy[col].mode()[0]
            df_copy[col].fillna(mode_value, inplace=True)
            print(f"  Imputed with mode: {mode_value}")
            
    
#%%   
# 3.8 - Set a professional style for all plots
plt.style.use('seaborn-v0_8') # Neutral style
sns.set_palette("husl")        # A colour palette that is colourblind-friendly (for accessibility)


# Define a function for a standard bar plot layout
def create_standard_barplot(data, x_col, title, x_label, y_label='Count', horizontal=False, figsize=(10, 6)):
    plt.figure(figsize=figsize)
    if horizontal:
        ax = sns.countplot(y=data[x_col], order=data[x_col].value_counts().index)
    else:
        ax = sns.countplot(x=data[x_col], order=data[x_col].value_counts().index)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    
    # Add value labels on top of bars
    for p in ax.patches:
        if horizontal:
            width = p.get_width()
            ax.text(width + 0.5, p.get_y() + p.get_height()/2., f'{int(width)}', ha='left', va='center')
        else:
            height = p.get_height()
            ax.text(p.get_x() + p.get_width()/2., height + 0.5, f'{int(height)}', ha='center', va='bottom')
            
    plt.tight_layout()
    plt.show()

#%%4.0 Visualisations

# 4.1 - Define a function to process and plot any multi-choice question
def analyse_multi_choice(data, column_name, title, figsize=(12, 8), top_n=None):
    """
    Analyses a column containing multi-choice answers separated by commas.
    Args:
        data: DataFrame
        column_name (str): Name of the column to analyse
        title (str): Plot title
        figsize (tuple): Figure size
        top_n (int): Only plot the top N choices. If None, plot all.
    """
    print(f"\n--- Analysing: {column_name} ---")
    
    # Check if the column exists and has data
    if column_name not in data.columns:
        print(f"Column '{column_name}' not found in DataFrame.")
        return
    if data[column_name].isnull().all():
        print(f"Column '{column_name}' is empty.")
        return
        
    # Split the multi-choice answers
    all_choices = []
    for response in data[column_name].dropna():
        choices = [choice.strip() for choice in str(response).split(',')]
        all_choices.extend(choices)
    
    # Count the frequency of each choice
    choice_counts = Counter(all_choices)
    
    # Create a DataFrame for plotting
    plot_df = pd.DataFrame.from_dict(choice_counts, orient='index').reset_index()
    plot_df.columns = ['Choice', 'Count']
    plot_df = plot_df.sort_values('Count', ascending=True) # Sort for horizontal bar plot
    
    # Apply top_n filter if specified
    if top_n is not None:
        plot_df = plot_df.tail(top_n) # tail because it's sorted ascending
        
    # Plot
    plt.figure(figsize=figsize)
    ax = sns.barplot(x='Count', y='Choice', data=plot_df, palette='husl')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Count', fontsize=12)
    plt.ylabel('')
    
    # Add value labels
    for p in ax.patches:
        width = p.get_width()
        ax.text(width + 0.5, p.get_y() + p.get_height()/2., f'{int(width)}', ha='left', va='center')
        
    plt.tight_layout()
    plt.show()
    
    # Also return the counts DataFrame for further analysis if needed
    return plot_df

# Tested if this function works on the Ethnicity column with this but will be adding to a dashboard so will make it appear as comment for transparency
#ethnicity_col = [col for col in df_copy.columns if 'ethnic' in col.lower()][0]
#ethnicity_result = analyse_multi_choice(df_copy, ethnicity_col, 'Ethnic/Cultural Background (Multiple Choice)')
#%%
#SECTION 1 DEMOGRAPHICS
#%%
#4.2 Visualisations
# COMBINED DEMOGRAPHIC DASHBOARD
print("CREATING COMBINED DEMOGRAPHIC DASHBOARD")
print("-"*10)#Will print - 10 times

# Create a 2x2 grid for all demographic visualisations
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
plt.suptitle('Demographic Profile of Muslimah Respondents', fontsize=20, fontweight='bold', y=0.98)

# Define a cohesive color palette
pastel_palette = sns.color_palette("pastel")
mako_palette = sns.color_palette("mako")
purples_palette = sns.color_palette("Purples")
husl_palette = sns.color_palette("husl", 8)

# 1. Age Distribution (Top Left) 
age_col = [col for col in df_copy.columns if 'age' in col.lower()][0]
age_counts = df_copy[age_col].value_counts()
age_order = ['18-24', '25-34', '35-44', '45-54', '55-64']
age_counts = age_counts.reindex(age_order)  # Ensure correct order

bars1 = ax1.bar(range(len(age_counts)), age_counts.values, color=pastel_palette[2:7])
ax1.set_title('Age Distribution', fontsize=16, fontweight='bold')
ax1.set_xlabel('Age Group', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.set_xticks(range(len(age_counts)))
ax1.set_xticklabels(age_counts.index, rotation=45, ha='right')

for bar, count in zip(bars1, age_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{count}', ha='center', va='bottom', fontweight='bold')

# 3. Religious Observance (Top Right)
religious_col = [col for col in df_copy.columns if 'religious' in col.lower()][0]
religious_order = ['Not very observant', 'Observant', 'Very observant', 'Prefer not to say']
religious_counts = df_copy[religious_col].value_counts().reindex(religious_order, fill_value=0)

bars2 = ax2.bar(range(len(religious_counts)), religious_counts.values, 
               color=mako_palette[2:6])
ax2.set_title('Religious Observance', fontsize=16, fontweight='bold')
ax2.set_xlabel('Level of Observance', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_xticks(range(len(religious_counts)))
ax2.set_xticklabels(religious_counts.index, rotation=45, ha='right')

for bar, count in zip(bars2, religious_counts.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{count}', ha='center', va='bottom', fontweight='bold')

# 4. Income Distribution (Bottom Left) 
income_col = [col for col in df_copy.columns if 'income' in col.lower()][0]
income_order = ['Under £1,000', '£1,000–£1,999', '£2,000–£2,999', '£3,000–£4,000', 'Over £4,000', 'Prefer not to say']
income_counts = df_copy[income_col].value_counts().reindex(income_order, fill_value=0)

bars3 = ax3.bar(range(len(income_counts)), income_counts.values, 
               color=purples_palette[2:8])
ax3.set_title('Monthly Income Distribution', fontsize=16, fontweight='bold')
ax3.set_xlabel('Income Bracket', fontsize=12)
ax3.set_ylabel('Count', fontsize=12)
ax3.set_xticks(range(len(income_counts)))
ax3.set_xticklabels(income_counts.index, rotation=45, ha='right')

for bar, count in zip(bars3, income_counts.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{count}', ha='center', va='bottom', fontweight='bold')

# 4.5 Ethnicity Distribution (Bottom Right) 
ethnicity_col = [col for col in df_copy.columns if 'ethnic' in col.lower()][0]

# Define the original option categories
ethnicity_categories = [
    "African (e.g. Somali, Nigerian, Sudanese)",
    "West Asian (Gulf, Iraqi, Türkiye, UAE)",
    "Balkan",
    "Caribbean",
    "Iranian/Persian",
    "Kurdish",
    "Levantine (e.g. Palestinian, Syrian, Lebanese)",
    "North African",
    "Southeast/East Asian (e.g. Malaysian, Indonesian)",
    "South Asian (e.g. Pakistani, Indian, Bangladeshi)",
    "White European (e.g. British, Polish, French)",
    "Central Asian"
]

#  Initialise counts for each category
ethnicity_counts = {category: 0 for category in ethnicity_categories}
other_count = 0

# Count selections for each category
for response in df_copy[ethnicity_col].dropna():
    response_str = str(response)
    
    # Check for each category in the response
    for category in ethnicity_categories:
        # Look for the category name (without the examples if needed)
        main_category = category.split('(')[0].strip()
        if main_category.lower() in response_str.lower() or category.lower() in response_str.lower():
            ethnicity_counts[category] += 1
    
    # Check for "Mixed" responses separately
    if 'mixed' in response_str.lower():
        other_count += 1

# Remove categories with zero counts
ethnicity_counts = {k: v for k, v in ethnicity_counts.items() if v > 0}

# Add "Mixed" category if any were found
if other_count > 0:
    ethnicity_counts["Mixed"] = other_count

# Create a sorted DataFrame for visualisation
ethnicity_df = pd.DataFrame(list(ethnicity_counts.items()), columns=['Ethnicity', 'Count'])
ethnicity_df = ethnicity_df.sort_values('Count', ascending=True)

# Use husl palette for colors
colors = sns.color_palette("husl", len(ethnicity_df))
bars4 = ax4.barh(ethnicity_df['Ethnicity'], ethnicity_df['Count'], color=colors)
ax4.set_title('Ethnic/Cultural Background', fontsize=16, fontweight='bold')
ax4.set_xlabel('Count', fontsize=12)
ax4.set_ylabel('Ethnicity', fontsize=12)

# Adjusting font size for ethnicity labels
ax4.tick_params(axis='y', labelsize=10)  # Smaller font for y-axis labels

for i, count in enumerate(ethnicity_df['Count']):
    ax4.text(count + 0.5, i, f'{count}', ha='left', va='center', fontweight='bold', fontsize=10)

# Adjusting the layout and display
plt.tight_layout(rect=[0, 0, 1, 0.96])  # Make room for suptitle
plt.show()

# Print summary statistics
print("\n DEMOGRAPHIC SUMMARY:")
print(f"Total respondents: {len(df_copy)}")
print(f"Age groups: {len(age_counts)}")
print(f"Religious observance levels: {len(religious_counts)}")
print(f"Income brackets: {len(income_counts)}")
print(f"Unique ethnicities: {len(ethnicity_counts)}")

# Print the ethnicity counts by category
print("\nEthnicity Counts by Category:")
for ethnicity, count in sorted(ethnicity_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"{ethnicity}: {count} ({(count/len(df_copy)*100):.1f}%)")

print("-"*10)#Will print - 10 times


#%%
# 4.51 - DEMOGRAPHIC SUMMARY STATISTICS
print("\n DEMOGRAPHIC SUMMARY STATISTICS")
print("-"*10)#Will print - 10 times

# Calculate summary statistics
total_respondents = len(df_copy)

print(f"Total Respondents: {total_respondents}")
print("\nAge Distribution:")
for age_group, count in age_counts.items():
    percentage = (count / total_respondents) * 100
    print(f"  {age_group}: {count} ({percentage:.1f}%)")

print("\nReligious Observance:")
for observance, count in religious_counts.items():
    percentage = (count / total_respondents) * 100
    print(f"  {observance}: {count} ({percentage:.1f}%)")

print("\nIncome Distribution:")
for income, count in income_counts.items():
    percentage = (count / total_respondents) * 100
    print(f"  {income}: {count} ({percentage:.1f}%)")

print("\nTop Ethnicities:")
for _, row in ethnicity_df.nlargest(5, 'Count').iterrows():
    percentage = (row['Count'] / total_respondents) * 100
    print(f"  {row['Ethnicity']}: {row['Count']} ({percentage:.1f}%)")
#%%
# 4.52 - SAVE COMBINED DEMOGRAPHIC REPORT
print("\n SAVED COMBINED DEMOGRAPHIC REPORT")
print("-"*10)#Will print - 10 times

# Save the combined visualisation
plt.figure(figsize=(20, 16))

plt.suptitle('Demographic Profile of Muslimah Respondents', fontsize=20, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('combined_demographic_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()  # Close the figure after saving

# Save demographic statistics
with open('demographic_summary_report.txt', 'w', encoding='utf-8') as f:
    f.write("DEMOGRAPHIC SUMMARY REPORT\n")
    f.write("=" * 40 + "\n\n")
    f.write(f"Total Respondents: {total_respondents}\n\n")
    
    f.write("AGE DISTRIBUTION:\n")
    f.write("-" * 20 + "\n")
    for age_group, count in age_counts.items():
        percentage = (count / total_respondents) * 100
        f.write(f"{age_group}: {count} ({percentage:.1f}%)\n")
    
    f.write("\nRELIGIOUS OBSERVANCE:\n")
    f.write("-" * 25 + "\n")
    for observance, count in religious_counts.items():
        percentage = (count / total_respondents) * 100
        f.write(f"{observance}: {count} ({percentage:.1f}%)\n")
    
    f.write("\nINCOME DISTRIBUTION:\n")
    f.write("-" * 22 + "\n")
    for income, count in income_counts.items():
        percentage = (count / total_respondents) * 100
        f.write(f"{income}: {count} ({percentage:.1f}%)\n")
    
    f.write("\nETHNICITY DISTRIBUTION:\n")
    f.write("-" * 24 + "\n")
    for _, row in ethnicity_df.iterrows():
        percentage = (row['Count'] / total_respondents) * 100
        f.write(f"{row['Ethnicity']}: {row['Count']} ({percentage:.1f}%)\n")

print(" Q5-8 Combined demographic dashboard saved as 'combined_demographic_dashboard.png'")
print(" Demographic summary saved as 'demographic_summary_report.txt'")
print(" All demographic visualisations combined on one page!")

print("\n DEMOGRAPHIC ANALYSIS COMPLETE!")
print("-"*10)#Will print - 10 times
#%%
# 5.1 - Visualisation of Q9: Where do you usually shop?
shop_col = [col for col in df_copy.columns if 'shop' in col.lower() and 'swimwear' in col.lower()][0]

# 1. Create a copy of the data and define main categories
shop_series = df_copy[shop_col].copy()
fixed_categories = [
    'Online modestwear brands (e.g. Modanisa, Aab)',
    'Mainstream fashion retailers (e.g. H&M, Nike, ASOS)',
    'Local stores or markets',
    'I sew/customise my own',
    'I don’t buy modest swimwear'
]

# 2. Separate main categories from "Other" responses
main_categories_data = shop_series[shop_series.isin(fixed_categories)]
other_responses_series = shop_series[~shop_series.isin(fixed_categories)]

# 3. Create Figure with 2 subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# SUBPLOT 1: PIE CHART (Main Categories + grouped "Other") 
# Group all "Other" into one category for the pie chart
shop_series_for_pie = shop_series.apply(lambda x: x if x in fixed_categories else 'Other (Specified)')
shop_data_pie = shop_series_for_pie.value_counts()

colors_pie = sns.color_palette('pastel')[0:len(shop_data_pie)]
wedges, texts, autotexts = ax1.pie(shop_data_pie.values, labels=shop_data_pie.index, colors=colors_pie, 
                                    autopct='%1.1f%%', startangle=90, textprops={'fontsize': 10})

for autotext in autotexts:
    autotext.set_color('black')
    autotext.set_fontweight('bold')
ax1.set_title('A) Typical Shopping Venues for Modest Swimwear\n(Main Categories)', fontsize=14, fontweight='bold', pad=20)
ax1.axis('equal')

#  SUBPLOT 2: BAR CHART (Detailed "Other" Responses) 
if not other_responses_series.empty:
    other_counts = other_responses_series.value_counts()
    # Plot horizontal bar chart for readability
    bars = ax2.barh(other_counts.index, other_counts.values, color=sns.color_palette("Set2"))
    ax2.set_title('B) "Other" Responses', fontsize=14, fontweight='bold', pad=20)
    ax2.set_xlabel('Count of Responses')
    # Add value labels to the bars
    for i, (value, name) in enumerate(zip(other_counts.values, other_counts.index)):
        ax2.text(value + 0.1, i, f' {value}', ha='left', va='center', fontweight='bold')
    ax2.tick_params(axis='y', labelsize=10)
else:
    ax2.text(0.5, 0.5, 'No "Other" responses provided', ha='center', va='center', transform=ax2.transAxes, fontsize=12)
    ax2.set_title('B) Detailed Breakdown of "Other" Responses', fontsize=14, fontweight='bold')
    ax2.set_axis_off() # Hide axes if there's no data

plt.suptitle('Q9: Shopping Venues for Modest Swimwear', fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96]) 
plt.show()

# 4. Print the data for visibility for the report.
print("Q9 MAIN CATEGORIES (Counts):")
print(shop_data_pie)
print("\n" + "-"*10)
print("Q9'OTHER' RESPONSES (Counts):")
print("-"*10)#Will print - 10 times
if not other_responses_series.empty:
    for response, count in other_responses_series.value_counts().items():
        print(f"- {response}: {count}")
else:
    print("No detailed 'Other' responses to show.")
#%%
print("\nPURCHASE FREQUENCY ANALYSIS")
print("-" * 30)

# Create a single figure
plt.figure(figsize=(10, 6))

# Q10: Frequency of PURCHASING modest swimwear
q10_col = [col for col in df_copy.columns if 'how often' in col.lower() and 'purchase' in col.lower() and 'swimwear' in col.lower()]
if not q10_col:
    q10_col = [col for col in df_copy.columns if 'purchase' in col.lower() and 'swimwear' in col.lower()]

if q10_col:
    q10_col = q10_col[0]
    
    # Check what we're working with
    print(f"Column: {q10_col}")
    print("Unique values:", df_copy[q10_col].unique())
    
    q10_counts = df_copy[q10_col].value_counts()
    
    # Use the natural order from the data (most frequent first)
    q10_counts = q10_counts.sort_values(ascending=False)
    
    print("Data-driven order for plotting:", q10_counts.index.tolist())
    print("Value counts:")
    print(q10_counts)
    
    # Color palette for purchase frequency
    colors_purchase = ['#FFB3BA', '#FFDFBA', '#FFFFBA', '#BAFFC9']
    
    bars = plt.bar(q10_counts.index, q10_counts.values, 
                   color=colors_purchase[:len(q10_counts)])
    
    plt.title('Q10: How Often Do You Purchase Modest Swimwear?', 
              fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Purchase Frequency', fontsize=11, fontweight='bold')
    plt.ylabel('Number of Respondents', fontsize=11, fontweight='bold')
    plt.xticks(rotation=45)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                f'{int(height)}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.show()

else:
    print("Purchase frequency column not found")

#%%# 5.3 - Visualisation Q11: When do you need it? 
need_col = [col for col in df_copy.columns if 'need' in col.lower() and 'swimwear' in col.lower()][0]
need_result = analyse_multi_choice(df_copy, need_col, 'Occasions Requiring Modest Swimwear')

# PRINT THE RESULTS
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print(" Q11 RESULTS: OCCASIONS REQUIRING MODEST SWIMWEAR")
print("-"*10) #Will print - 10 times

if need_result is not None and not need_result.empty:
    print(f"\nTotal occasions selected: {need_result['Count'].sum()}")
    print(f"Number of respondents: {len(df_copy[need_col].dropna())}")
    
    print("\ TOP OCCASIONS:")
    for i, (_, row) in enumerate(need_result.iterrows(), 1):
        percentage = (row['Count'] / len(df_copy[need_col].dropna())) * 100
        print(f"   {i}. {row['Choice']}: {row['Count']} people ({percentage:.1f}%)")
        
    # Additional insight - most common occasion
    top_occasion = need_result.nlargest(1, 'Count')
    if not top_occasion.empty:
        print(f"\n MOST COMMON OCCASION: '{top_occasion['Choice'].iloc[0]}' "
              f"({top_occasion['Count'].iloc[0]} people)")
        
else:
    print(" No results available for Q11 analysis")
    # Q11: When do you need modest swimwear?
    print(f"\n  Q11: When do you usually need modest swimwear?")
    q11_col = [col for col in df_copy.columns if 'when do you usually need' in col.lower()]

#%%
# Q12: Price willing to pay
print("\n Q12: Price Willing to Pay")
q12_col = [col for col in df_copy.columns if 'pay' in col.lower() or 'price' in col.lower()]
if q12_col:
    q12_col = q12_col[0]
    # Define order for this ordinal variable
    price_order = ['Under £30', '£30-£40', '£40-£50', '£50-£60', '£60-£70', '£70-£80', '£80-£100']
    q12_counts = df_copy[q12_col].value_counts().reindex(price_order, fill_value=0)
    
    plt.figure(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(q12_counts)))
    bars = plt.bar(range(len(q12_counts)), q12_counts.values, color=colors)
    
    plt.title('Willingness to Pay', fontsize=16, fontweight='bold')
    plt.xlabel('Price Bracket')
    plt.ylabel('Number of Responses')
    plt.xticks(range(len(q12_counts)), q12_counts.index, rotation=45, ha='right')
    
    for bar, count in zip(bars, q12_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
#%%
# Q13: Typical size
print("\n Q13: Typical Size Worn")
q13_col = [col for col in df_copy.columns if 'size' in col.lower() and 'typically' in col.lower()]
if q13_col:
    q13_col = q13_col[0]
    q13_counts = df_copy[q13_col].value_counts()
    
    plt.figure(figsize=(12, 6))
    colors = plt.cm.plasma(np.linspace(0, 1, len(q13_counts)))
    bars = plt.bar(range(len(q13_counts)), q13_counts.values, color=colors)
    
    plt.title('Typical Size Worn for Modest Swimwear', fontsize=16, fontweight='bold')
    plt.xlabel('Size')
    plt.ylabel('Number of Responses')
    plt.xticks(range(len(q13_counts)), q13_counts.index, rotation=45, ha='right')
    
    for bar, count in zip(bars, q13_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
#%%
# 6.1 - Define Q14 Likert Columns
q14_likert_columns = [
    'Fit/Sizing', 
    'Colour/ Design options',
    'Fabric Quality',
    'Comfort',
    'Coverage/ Covering the awrah',
    'Durability',
    'Swim performance',
    'Affordability'
]

# Verify all 8 columns exist
existing_cols = []
for col in q14_likert_columns:
    if col in df_copy.columns:
        existing_cols.append(col)
        print(f"✓ Confirmed in DataFrame: {col}")
    else:
        print(f"x NOT FOUND: '{col}'")

likert_columns = existing_cols
print(f"\nFinal list of {len(likert_columns)} Q14 Likert columns:")
print(likert_columns)
#%%#%%
# 6.2 - Define the consistent order for Q14 Likert responses
likert_order_q14 = [
    '1-It does not.',
    '2- It slightly meets my expectations.', 
    '3-It meets my basic expectations.',
    '4- It meets them well.',
    '5- To my highest standards.'
]

# Create shorter labels for plotting
likert_labels_short_q14 = [
    'Does Not', 
    'Slightly Meets', 
    'Meets Basic', 
    'Meets Well', 
    'Highest Standard'
]

print("Defined Q14 Likert order and labels:")
for i, (full, short) in enumerate(zip(likert_order_q14, likert_labels_short_q14)):
    print(f"{i+1}. {full} -> {short}")

#%%
# 6.3 - Creating a Microsoft Forms-style diverging stacked bar chart for Likert items to mimic the results visualisation in the original questionaire analysis.


def plot_likert_forms_style(data, column_name, response_order, title, figsize=(10, 6)):
    """
    Creates a diverging stacked bar chart in the style of Microsoft Forms.
    """
    # Count the values, ensuring the order is maintained
    value_counts = data[column_name].value_counts().reindex(response_order, fill_value=0)
    percentages = (value_counts / value_counts.sum()) * 100
    
    # Create diverging positions (negative for left, positive for right)
    # For 5-point scale: positions 1-2 negative, 3 neutral, 4-5 positive
    left_values = percentages.iloc[0:2].sum()  # "Does not" + "Slightly meets"
    neutral_value = percentages.iloc[2]         # "Meets basic"
    right_values = percentages.iloc[3:5].sum()  # "Meets well" + "Highest standard"
    
    # Create the plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Colors - Red for negative, Gray for neutral, Green for positive
    colors = ['#FF4B4B', '#FF9E4B', '#D9D9D9', '#4BAEFF', '#4BCA81']
    
    # Plot left side (negative responses)
    ax.barh(0, left_values, color=colors[0], label=response_order[0])
    ax.barh(0, percentages.iloc[1], left=percentages.iloc[0], color=colors[1], label=response_order[1])
    
    # Plot neutral (center)
    ax.barh(0, neutral_value, left=left_values, color=colors[2], label=response_order[2])
    
    # Plot right side (positive responses)
    ax.barh(0, percentages.iloc[3], left=left_values + neutral_value, color=colors[3], label=response_order[3])
    ax.barh(0, percentages.iloc[4], left=left_values + neutral_value + percentages.iloc[3], 
            color=colors[4], label=response_order[4])
    
    # Remove y-axis as we're only plotting one category
    ax.set_yticks([])
    
    # Set x-axis as percentage
    ax.set_xlim(0, 100)
    ax.set_xlabel('Percentage of Responses (%)', fontsize=12)
    
    # Add value labels in each segment
    x_positions = [0, 
                  percentages.iloc[0], 
                  percentages.iloc[0] + percentages.iloc[1],
                  left_values,
                  left_values + neutral_value,
                  left_values + neutral_value + percentages.iloc[3]]
    
    for i, (value, color) in enumerate(zip(percentages.values, colors)):
        if value > 0:  # Only label segments with responses
            if i < 2:  # Left side labels
                x_center = x_positions[i] + value/2
                ax.text(x_center, 0, f'{value:.1f}%', ha='center', va='center', 
                       fontweight='bold', fontsize=10, color='white')
            elif i == 2:  # Neutral label
                x_center = left_values + value/2
                ax.text(x_center, 0, f'{value:.1f}%', ha='center', va='center', 
                       fontweight='bold', fontsize=10, color='black')
            else:  # Right side labels
                x_center = x_positions[i] + value/2
                ax.text(x_center, 0, f'{value:.1f}%', ha='center', va='center', 
                       fontweight='bold', fontsize=10, color='white')
    
    # Add title and legend
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Create a custom legend outside the plot
    legend_labels = [f'{label} ({value:.1f}%)' for label, value in zip(response_order, percentages.values)]
    ax.legend(legend_labels, bbox_to_anchor=(1.05, 1), loc='upper left', 
              frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.show()
    
    return value_counts

#%%
# 6.4 - Create a clustered stacked bar chart for all Q14 items,
# attempting to mimic the microsoft forms style as it is the most efficient visually.

if likert_columns:
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # For our likerts bar we are using pastel colour pallette.
    colors = [
        '#FFB6C1',  # Light pink for negative (1)
        '#FFD1DC',  # Very light pink for slightly negative (2)  
        '#E6E6FA',  # Lavender for neutral (3)
        '#B5EAD7',  # Mint green for positive (4)
        '#A2D2FF'   # Light blue for very positive (5)
    ]
    
    # Prepare data: calculate percentages for each attribute
    attribute_data = []
    attribute_names = []
    
    for col in likert_columns:
        value_counts = df_copy[col].value_counts().reindex(likert_order_q14, fill_value=0)
        percentages = (value_counts / value_counts.sum()) * 100
        attribute_data.append(percentages.values)
        # Shorten long attribute names for better display
        short_name = col if len(col) < 25 else col[:22] + '...'
        attribute_names.append(short_name)
    
    # Convert to numpy array for easier plotting
    data_matrix = np.array(attribute_data)
    
    # Set up bar positions
    x_pos = np.arange(len(attribute_names))
    bar_width = 0.8
    
    # Plot stacked bars for each attribute
    bottom = np.zeros(len(attribute_names))
    
    for i in range(5):  # For each of the 5 response options
        bars = ax.bar(x_pos, data_matrix[:, i], bar_width, bottom=bottom, 
                     color=colors[i], label=likert_labels_short_q14[i], 
                     edgecolor='white', linewidth=1)
        bottom += data_matrix[:, i]
    
    # Customize the chart
    ax.set_xlabel('Swimwear Attributes', fontsize=12, fontweight='bold', color='#555555')
    ax.set_ylabel('Percentage of Responses (%)', fontsize=12, fontweight='bold', color='#555555')
    ax.set_title('Q14: Satisfaction with Current Modest Swimwear Across Different Attributes', 
                 fontsize=16, fontweight='bold', pad=20, color='#6A0DAD')
    
    # Set x-axis ticks and labels
    ax.set_xticks(x_pos)
    ax.set_xticklabels(attribute_names, rotation=45, ha='right', fontsize=10)
    
    # Set y-axis limits and grid
    ax.set_ylim(0, 100)
    ax.grid(axis='y', linestyle='--', alpha=0.3, color='#DDDDDD')
    
    # Remove chart borders
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color('#DDDDDD')
    ax.spines['left'].set_color('#DDDDDD')
    
    # Add value labels on each segment (only if segment is large enough)
    for i, attr_data in enumerate(attribute_data):
        bottom = 0
        for j, value in enumerate(attr_data):
            if value > 5:  # Only label segments larger than 5%
                x_center = i
                y_center = bottom + value/2
                text_color = '#7A4B6E' if j < 2 else '#5D5D5D' if j == 2 else '#2E5C8A'
                ax.text(x_center, y_center, f'{value:.1f}%', 
                       ha='center', va='center', fontweight='bold', 
                       fontsize=9, color=text_color)
            bottom += value
    
    # Add legend
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
              frameon=True, fancybox=True, shadow=True,
              facecolor='#F8F9FA', edgecolor='#DDDDDD',
              title='Response Scale', title_fontsize=11)
    
    plt.tight_layout()
    plt.show()
    
    # Print a summary table
    print("Q:14 Satisfaction Distribution by Attribute (%):")
    print("-"*10)#Will print - 10 times
    header = "Attribute" + " " * 25
    for response in likert_labels_short_q14:
        header += f"{response:>15}"
    print(header)
    print("-" * 10)#Will print - 10 times
    
    for i, (col, percentages) in enumerate(zip(likert_columns, attribute_data)):
        # Shorten attribute name for table
        short_name = col if len(col) < 30 else col[:27] + '...'
        row = f"{short_name:30}"
        for pct in percentages:
            row += f"{pct:15.1f}"
        print(row)

else:
    print("No Likert columns available for analysis.")
#%% 
# DASHBOARD: MODESTY DEFINITION VS RELIGIOUS OBSERVANCE
 
#Q15
# Create a 2x2 dashboard layout
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 14))
fig.suptitle('Q15:Modesty Definition vs Religious Observance Analysis', fontsize=20, fontweight='bold', y=0.98)

# Get the data for both questions
religious_col = [col for col in df_copy.columns if 'religious observance' in col.lower()][0]
modesty_col = [col for col in df_copy.columns if 'modesty/coverage' in col.lower() or 'look like to you' in col.lower()][0]

# 1. Modesty Definition Distribution (Top Left)
if modesty_col:
    q15_counts = df_copy[modesty_col].value_counts()
    
    # Shorten labels for better display
    short_labels = []
    for label in q15_counts.index:
        if 'Skin fit, but no skin visible' in label:
            short_labels.append('Skin fit, no skin visible')
        elif 'Loose fit from neck to just below' in label:
            short_labels.append('Loose fit to below knees')
        elif 'Loose fit from neck to toe' in label:
            short_labels.append('Loose fit neck to toe')
        else:
            short_labels.append(label)
    
    colors = ['#6BCA8E', '#A2D9A0', '#FFB366']
    wedges, texts, autotexts = ax1.pie(q15_counts.values, labels=short_labels, 
                                      colors=colors[:len(q15_counts)], autopct='%1.1f%%', startangle=90)
    
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
    ax1.set_title('A) Definition of Modesty/Coverage', fontsize=14, fontweight='bold')

# 2. Religious Observance Distribution (Top Right)
if religious_col:
    religious_order = ['Not very observant', 'Observant', 'Very observant', 'Prefer not to say']
    religious_counts = df_copy[religious_col].value_counts().reindex(religious_order, fill_value=0)
    
    colors = ['#FF9F9F', '#FFCF9F', '#9FFF9F', '#9F9FFF']
    wedges, texts, autotexts = ax2.pie(religious_counts.values, labels=religious_counts.index, 
                                      colors=colors, autopct='%1.1f%%', startangle=90)
    
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
    ax2.set_title('B) Level of Religious Observance', fontsize=14, fontweight='bold')

# 3. Cross-tabulation: Modesty Definition by Religious Observance (Bottom Left)
if modesty_col and religious_col:
    # Create cross-tabulation
    cross_tab = pd.crosstab(df_copy[modesty_col], df_copy[religious_col])
    
    # Reindex to maintain consistent order
    modesty_order = [
        'Skin fit, but no skin visible (except hands or face)',
        'Loose fit from neck to just below the knees, legs are covered but skin tight.',
        'Loose fit from neck to toe, no visible shape of body.'
    ]
    
    religious_order = ['Not very observant', 'Observant', 'Very observant', 'Prefer not to say']
    
    cross_tab = cross_tab.reindex(index=modesty_order, columns=religious_order, fill_value=0)
    
    # Create stacked bar chart
    bar_width = 0.8
    x_pos = np.arange(len(modesty_order))
    
    bottom = np.zeros(len(modesty_order))
    colors = ['#FF9F9F', '#FFCF9F', '#9FFF9F', '#9F9FFF']
    
    for i, religion in enumerate(religious_order):
        ax3.bar(x_pos, cross_tab[religion].values, bar_width, bottom=bottom, 
                label=religion, color=colors[i])
        bottom += cross_tab[religion].values
    
    ax3.set_title('C) Modesty Definition by Religious Observance', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Modesty Definition', fontsize=12)
    ax3.set_ylabel('Number of Responses', fontsize=12)
    
    # Shorten x-axis labels
    short_modesty_labels = ['Skin fit\nno skin visible', 'Loose fit\nto below knees', 'Loose fit\nneck to toe']
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_modesty_labels)
    
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add value labels
    for i, modesty_type in enumerate(modesty_order):
        total = cross_tab.loc[modesty_type].sum()
        ax3.text(i, total + 0.5, f'{total}', ha='center', va='bottom', fontweight='bold')

# 4. Percentage Distribution (Bottom Right)
if modesty_col and religious_col:
    # Calculate percentage distribution
    percent_tab = pd.crosstab(df_copy[modesty_col], df_copy[religious_col], normalize='columns') * 100
    
    # Reindex for consistency
    percent_tab = percent_tab.reindex(index=modesty_order, columns=religious_order, fill_value=0)
    
    # Create heatmap
    im = ax4.imshow(percent_tab.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=100)
    
    ax4.set_title('D) Modesty Definition by Religious Observance (%)\n', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Religious Observance', fontsize=12)
    ax4.set_ylabel('Modesty Definition', fontsize=12)
    
    # Set ticks
    ax4.set_xticks(range(len(religious_order)))
    ax4.set_xticklabels(religious_order, rotation=45, ha='right')
    ax4.set_yticks(range(len(modesty_order)))
    
    # Shorten y-axis labels
    short_modesty_labels = ['Skin fit, no skin visible', 'Loose fit to below knees', 'Loose fit neck to toe']
    ax4.set_yticklabels(short_modesty_labels)
    
    # Add values to heatmap
    for i in range(len(modesty_order)):
        for j in range(len(religious_order)):
            value = percent_tab.iloc[i, j]
            if value > 0:  # Only show values greater than 0
                text_color = 'white' if value > 50 else 'black'
                ax4.text(j, i, f'{value:.1f}%',
                        ha="center", va="center", color=text_color, fontweight='bold')
    
    # Add colourbar
    cbar = plt.colorbar(im, ax=ax4)
    cbar.set_label('Percentage (%)', fontsize=12)

plt.tight_layout()
plt.savefig('modesty_vs_religious_observance_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()

 
# STATISTICAL ANALYSIS
 
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print("STATISTICAL ANALYSIS: Modesty Definition vs Religious Observance")
#Will print - 10 times

if modesty_col and religious_col:
    # Create a clean dataframe for analysis
    analysis_df = df_copy[[modesty_col, religious_col]].dropna()
    
    # Chi-square test for independence
    
    cross_tab = pd.crosstab(analysis_df[modesty_col], analysis_df[religious_col])
    chi2, p_value, dof, expected = chi2_contingency(cross_tab)
    
    print(f"Chi-square test results:")
    print(f"Chi2 statistic: {chi2:.3f}")
    print(f"P-value: {p_value:.4f}")
    print(f"Degrees of freedom: {dof}")
    
    if p_value < 0.05:
        print("✓ Statistically significant relationship between modesty definition and religious observance (p < 0.05)")
    else:
        print("x No statistically significant relationship between modesty definition and religious observance (p ≥ 0.05)")
    
    # Calculate percentage distribution
    print("\nModesty definition by religious observance (%):")
    print("-" * 10) #Will print - 10 times
    
    percent_tab = pd.crosstab(analysis_df[modesty_col], analysis_df[religious_col], normalize='columns') * 100
    print(percent_tab.round(1))
    
    # Key insights
    print("\n KEY INSIGHTS:")
    print("-" * 10) #Will print - 10 times
    
    # Find the most common modesty definition for each religious group
    for religion in religious_order:
        if religion in percent_tab.columns:
            most_common_modesty = percent_tab[religion].idxmax()
            percentage = percent_tab[religion].max()
            
            # Shorten the modesty definition for display
            if 'Skin fit' in most_common_modesty:
                short_def = "Skin fit, no skin visible"
            elif 'just below' in most_common_modesty:
                short_def = "Loose fit to below knees"
            else:
                short_def = "Loose fit neck to toe"
                
            print(f"• {religion}: Most common definition is '{short_def}' ({percentage:.1f}%)")
    
    # Compare strictness of modesty definitions
    print(f"\n• Strictness of modesty definitions by religious observance:")
    for religion in religious_order:
        if religion in percent_tab.columns:
            strict_definition = percent_tab.loc['Loose fit from neck to toe, no visible shape of body.', religion]
            print(f"  {religion}: {strict_definition:.1f}% prefer 'Loose fit neck to toe' (strictest definition)")

 
# ADDITIONAL ANALYSIS: TRENDS IN MODESTY DEFINITION
 
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print("TREND ANALYSIS: Modesty Definition Strictness")
print("-"*10) #Will print - 10 times

if modesty_col and religious_col:
    # Create a strictness score (1=least strict, 3=most strict)
    strictness_map = {
        'Skin fit, but no skin visible (except hands or face)': 1,
        'Loose fit from neck to just below the knees, legs are covered but skin tight.': 2,
        'Loose fit from neck to toe, no visible shape of body.': 3
    }
    
    analysis_df['strictness_score'] = analysis_df[modesty_col].map(strictness_map)
    
    # Calculate average strictness by religious observance
    avg_strictness = analysis_df.groupby(religious_col)['strictness_score'].mean()
    
    print("Average strictness score by religious observance:")
    print("-" * 10)#Will print - 10 times
    for religion, score in avg_strictness.items():
        print(f"{religion}: {score:.2f}")
    
    # Test for correlation
    
    # Group data by religious observance
    groups = [analysis_df[analysis_df[religious_col] == religion]['strictness_score'] 
              for religion in religious_order if religion in analysis_df[religious_col].unique()]
    
    f_stat, p_value_anova = f_oneway(*groups)
    
    print(f"\nANOVA test for strictness score differences:")
    print(f"F-statistic: {f_stat:.3f}")
    print(f"P-value: {p_value_anova:.4f}")
    
    if p_value_anova < 0.05:
        print("✓ Statistically significant difference in strictness scores across religious groups")
    else:
        print("x No statistically significant difference in strictness scores across religious groups")

print("\n Dashboard and analysis completed!")


#%%
# 
# COMPREHENSIVE ANALYSIS OF Q17 RESPONSES FROM DATAFRAME
# 

#  Initialise NLP tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Add custom stop words specific to this context
custom_stopwords = {
    'swimwear', 'modest', 'swim', 'wear', 'would', 'could', 'also', 'even', 
    'get', 'make', 'like', 'one', 'much', 'many', 'something', 'anything',
    'really', 'very', 'quite', 'well', 'good', 'great', 'need', 'want',
    'thing', 'things'
}
stop_words.update(custom_stopwords)

# Define domain-specific terms to preserve
domain_terms = {
    'hijab', 'awrah', 'coverage', 'modesty', 'islamic', 'muslim', 'covering',
    'loose', 'tight', 'fitting', 'material', 'fabric', 'drying', 'fast-drying',
    'lightweight', 'comfortable', 'comfort', 'practical', 'adjustable', 'built-in',
    'ethical', 'eco-friendly', 'uv', 'protection', 'pockets', 'design', 'athletic',
    'sleek', 'cultural', 'patterns', 'utility', 'features', 'cover-up', 'abaya',
    'jilbab', 'khimar', 'niqabi', 'mahram', 'non-mahram', 'hayaa', 'haya',
    'body', 'shape', 'skin', 'water', 'dry', 'wet', 'heavy', 'light', 'fit',
    'size', 'secure', 'safe', 'easy', 'accessible', 'inclusive'
}
# Define a custom mapping for semantic grouping - ADD THIS
semantic_grouping = {
    # Comfort
    'comfortable': 'comfort',
    'comfy': 'comfort',
    'comfortability': 'comfort',
    # Adjust
    'adjustability': 'adjustable',
    'adjusting': 'adjustable',
    'adjust': 'adjustable',
    # Practical
    'practicality': 'practical',
    # Cover
    'coverage': 'cover',
    'covering': 'cover',
    'covered': 'cover',
    # Secure
    'security': 'secure',
    'securely': 'secure',
    # Dry
    'drying': 'dry',
    'dries': 'dry',
    'quickdry': 'dry',
    'quick_dry': 'dry',
    'fastdrying': 'dry',
    'fast_drying': 'dry',
    # Light
    'lightweight': 'light',
    'lightweighted': 'light',
    # Heavy
    'heaviness': 'heavy',
    'heavyweight': 'heavy',
    # Fit
    'fitted': 'fit',
    'fitting': 'fit',
    # Safe
    'safety': 'safe',
    # Easy
    'easily': 'easy',
    'ease': 'easy',
    # Use
    'usable': 'use',
    'usability': 'use',
    'using': 'use',
    # Modest
    'modesty': 'modest',
    # Islamic
    'islam': 'islamic',

}
def advanced_text_processing(text):
    """
    Advanced text processing with domain-specific preservation
    """
    # Handle empty/NaN inputs first - return empty string
    if pd.isna(text) or text == '' or str(text).strip() == '':
        return ""
    
    try:
        text = str(text).lower()
        
        # Preserve domain-specific terms and negations
        text = re.sub(r'\b(not|no|don\'t|doesn\'t|isn\'t|aren\'t|wasn\'t|weren\'t)\s+(\w+)', r'not_\2', text)
        
        # Remove URLs, special characters, but preserve domain terms
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s\-\_]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # If text becomes empty after cleaning
        if text == '':
            return ""
        
        # Tokenize and process
        tokens = text.split()
        processed_tokens = []
        
        for token in tokens:
            # 1. FIRST, check for custom semantic grouping
            if token in semantic_grouping:
                token = semantic_grouping[token] # Replace with canonical form

            # 2. THEN, preserve domain terms and negations
            if token in domain_terms or token.startswith('not_'):
                processed_tokens.append(token)
                continue
                
            # 3. Remove stopwords
            if token in stop_words or len(token) < 3:
                continue
                
            # 4. FINALLY, lemmatize
            lemma = lemmatizer.lemmatize(token)
            processed_tokens.append(lemma)
        
        # Ensure we return a string, even if all tokens were filtered out
        return ' '.join(processed_tokens) if processed_tokens else ""
        
    except Exception as e:
        print(f"Error processing text: {text}. Error: {e}")
        return ""  # Return empty string on error

 
# GET RESPONSES FROM DATAFRAME
 

# Find the Q17 column
q17_col = [col for col in df_copy.columns if 'why did you select' in col.lower()]
if not q17_col:
    # Try alternative column name patterns
    q17_col = [col for col in df_copy.columns if 'reference to previous' in col.lower() or 'why select' in col.lower()]

if q17_col:
    q17_col = q17_col[0]
    print(f"Found Q17 column: {q17_col}")
    
    # Get responses from DataFrame
    q17_responses = df_copy[q17_col].dropna()
    print(f"Number of responses: {len(q17_responses)}")
    
    # Display first few responses to verify
    print("\nSample responses:")
    for i, response in enumerate(q17_responses.head(3)):
        print(f"{i+1}. {response}")
else:
    print("Q17 column not found. Check column names:")
    for col in df_copy.columns:
        print(f"  - {col}")
    # Exit or handle missing column
    q17_responses = pd.Series([])

 
# TEXT ANALYSIS
 

if not q17_responses.empty:
    # Process all responses
    processed_responses = q17_responses.apply(advanced_text_processing)
    
    # Combine all text for analysis
    all_text = ' '.join(processed_responses)
    
    # Word frequency analysis
    word_freq = Counter(all_text.split())
    
    # Remove single-character words and filter
    meaningful_words = {word: count for word, count in word_freq.items() 
                       if len(word) > 2 and count > 1}
    
    print(f"\nTotal unique words: {len(word_freq)}")
    print(f"Meaningful words (after filtering): {len(meaningful_words)}")
    
     
    # CREATE DASHBOARD
     
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Reasons for Feature Selection in Modest Swimwear', 
                 fontsize=22, fontweight='bold', y=0.98)
    
    # 1. Word Cloud (Top Left)
    wordcloud = WordCloud(width=800, height=600, background_color='white', 
                         colormap='viridis', max_words=100).generate(all_text)
    ax1.imshow(wordcloud, interpolation='bilinear')
    ax1.set_title('A) Most Frequent Words in Responses', fontsize=16, fontweight='bold')
    ax1.axis('off')
    
    # 2. Top Words Bar Chart (Top Right)
    top_words = dict(sorted(meaningful_words.items(), key=lambda x: x[1], reverse=True)[:15])
    colors = plt.cm.Set3(np.linspace(0, 1, len(top_words)))
    
    ax2.barh(range(len(top_words)), list(top_words.values()), color=colors)
    ax2.set_title('B) Top 15 Most Frequent Words', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Frequency', fontsize=12)
    ax2.set_yticks(range(len(top_words)))
    ax2.set_yticklabels(list(top_words.keys()))
    
    for i, count in enumerate(top_words.values()):
        ax2.text(count + 0.5, i, f'{count}', ha='left', va='center', fontweight='bold')
    
    # 3. Theme Analysis (Bottom Left)
    themes = {
        'modesty_coverage': ['awrah', 'coverage', 'covering', 'modesty', 'cover', 'covered', 'body', 'shape', 'skin'],
        'comfort_practicality': ['comfortable', 'comfort', 'practical', 'easy', 'wear', 'use', 'accessible'],
        'material_properties': ['material', 'fabric', 'drying', 'fast-drying', 'lightweight', 'heavy', 'wet', 'dry', 'water'],
        'hijab_design': ['hijab', 'built-in', 'head', 'cover', 'secure', 'adjustable'],
        'safety_functionality': ['safe', 'secure', 'adjustable', 'fit', 'size', 'function'],
        'religious_cultural': ['islamic', 'muslim', 'religious', 'cultural', 'haya', 'modest']
    }
    
    theme_counts = {theme: 0 for theme in themes.keys()}
    theme_examples = {theme: [] for theme in themes.keys()}
    
    for response in q17_responses:
        response_lower = str(response).lower()
        for theme, keywords in themes.items():
            if any(keyword in response_lower for keyword in keywords):
                theme_counts[theme] += 1
                if len(theme_examples[theme]) < 2:
                    theme_examples[theme].append(response[:100] + "..." if len(response) > 100 else response)
    
    # Plot theme frequency
    themes_sorted = dict(sorted(theme_counts.items(), key=lambda x: x[1], reverse=True))
    colors = plt.cm.Paired(np.linspace(0, 1, len(themes_sorted)))
    
    bars = ax3.bar(range(len(themes_sorted)), themes_sorted.values(), color=colors)
    ax3.set_title('C) Main Themes in Responses', fontsize=16, fontweight='bold')
    ax3.set_xlabel('Themes', fontsize=12)
    ax3.set_ylabel('Number of Responses', fontsize=12)
    ax3.set_xticks(range(len(themes_sorted)))
    ax3.set_xticklabels([t.replace('_', '\n').title() for t in themes_sorted.keys()], rotation=45, ha='right')
    
    for bar, count in zip(bars, themes_sorted.values()):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Sentiment Analysis (Bottom Right)
    sentiments = []
    for response in q17_responses:
        blob = TextBlob(str(response))
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        sentiments.append(sentiment)
    
    sentiment_counts = pd.Series(sentiments).value_counts()
    colors = ['#6BCA8E', '#E6E6FA', '#FF6B6B']  # Green, Gray, Red
    
    wedges, texts, autotexts = ax4.pie(sentiment_counts.values, labels=sentiment_counts.index, 
                                      colors=colors, autopct='%1.1f%%', startangle=90)
    
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
    ax4.set_title('D) Sentiment Analysis of Responses', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('q17_reasons_analysis_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()
    

if not q17_responses.empty:

    
    # DETAILED ANALYSIS REPORT
    print("\n" + "-"*10)
    print("DETAILED ANALYSIS REPORT: Q17 - Reasons for Feature Selection")
    print("-"*10)#Will print - 10 times
    
    print(f"\n BASIC STATISTICS:")
    print(f"   Total responses: {len(q17_responses)}")
    print(f"   Average response length: {q17_responses.apply(lambda x: len(str(x).split())).mean():.1f} words")
    
    print(f"\n TOP THEMES IDENTIFIED:")
    for theme, count in themes_sorted.items():
        percentage = (count / len(q17_responses)) * 100
        print(f"   {theme.replace('_', ' ').title()}: {count} responses ({percentage:.1f}%)")
    
    print(f"\n SENTIMENT DISTRIBUTION:")
    for sentiment, count in sentiment_counts.items():
        percentage = (count / len(q17_responses)) * 100
        print(f"   {sentiment}: {count} responses ({percentage:.1f}%)")
    
    # DATA-DRIVEN INSIGHTS AND RECOMMENDATIONS
    print("\n DATA-DRIVEN INSIGHTS:")
    # Get top themes with percentages
    top_themes = list(themes_sorted.items())[:3]
    for i, (theme, count) in enumerate(top_themes, 1):
        percentage = (count / len(q17_responses)) * 100
        print(f"   {i}. {theme.replace('_', ' ').title()} mentioned in {count} responses ({percentage:.1f}%)")
    
    # Show most frequent specific features
    material_related = sum(count for word, count in meaningful_words.items() 
                          if word in ['dry', 'light', 'material', 'fabric', 'water'])
    print(f"   {len(top_themes)+1}. Material properties (drying, weight, fabric) appear {material_related} times")
    
    hijab_related = sum(count for word, count in meaningful_words.items() 
                       if word in ['hijab', 'built-in', 'head', 'cover'])
    print(f"   {len(top_themes)+2}. Head covering functionality appears {hijab_related} times")
    
    print("\n DATA-DRIVEN RECOMMENDATIONS:")
    print(f"   1. Focus on {list(themes_sorted.keys())[0].replace('_', ' ')} - mentioned in {themes_sorted[list(themes_sorted.keys())[0]]} responses")
    print(f"   2. Address {list(themes_sorted.keys())[1].replace('_', ' ')} needs - mentioned in {themes_sorted[list(themes_sorted.keys())[1]]} responses")
    
    # Show specific feature priorities
    top_material_words = [word for word in meaningful_words if word in ['dry', 'light', 'material']]
    if top_material_words:
        top_mat_word = max(top_material_words, key=lambda x: meaningful_words[x])
        print(f"   3. Prioritize {top_mat_word}-related features (appears {meaningful_words[top_mat_word]} times)")
    
    if hijab_related > 0:
        print(f"   4. Develop hijab/head covering solutions (mentioned {hijab_related} times)")
    
    # Sentiment-based recommendation
    if sentiment_counts.idxmax() == "Positive":
        print(f"   5. Continue current positive trends ({sentiment_counts['Positive']} positive responses)")
    elif sentiment_counts.idxmax() == "Neutral":
        print(f"   5. Enhance features to increase positive sentiment (current responses mostly practical/neutral)")
    else:
        print(f"   5. Address concerns in negative responses ({sentiment_counts['Negative']} negative responses)")
    
    # Save detailed report
    with open('q17_detailed_analysis.txt', 'w', encoding='utf-8') as f:
        f.write("Q17 DETAILED ANALYSIS: Reasons for Feature Selection\n")
        f.write("-"*10 + "\n\n")
        f.write(f"Total responses analysed: {len(q17_responses)}\n\n")
        
        f.write("THEME ANALYSIS:\n")
        f.write("-"*10 + "\n")
        for theme, count in themes_sorted.items():
            f.write(f"{theme.replace('_', ' ').title()}: {count} responses\n")
        
        f.write("\nSENTIMENT ANALYSIS:\n")
        f.write("-"*10 + "\n")
        for sentiment, count in sentiment_counts.items():
            f.write(f"{sentiment}: {count} responses\n")
        
        f.write("\nTOP WORDS:\n")
        f.write("-"*10 + "\n")
        for word, count in list(top_words.items())[:10]:
            f.write(f"{word}: {count}\n")
        
        f.write("\nTHEME EXAMPLES:\n")
        f.write("-"*10 + "\n")
        for theme, examples in theme_examples.items():
            if examples:
                f.write(f"\n{theme.replace('_', ' ').title()}:\n")
                for example in examples:
                    f.write(f"  - {example}\n")
    
    print("\n Analysis complete! Files saved:")
    print("   - q17_reasons_analysis_dashboard.png")
    print("   - q17_detailed_analysis.txt")

else:
    print("No responses found for analysis.")
#%%
# Q19: Avoided swimming due to lack of options - HORIZONTAL BAR CHART
print("\n Q19: Avoided Swimming Due to Lack of Options")
q19_col = [col for col in df_copy.columns if 'avoided swimming' in col.lower()]
if q19_col:
    q19_col = q19_col[0]
    q19_counts = df_copy[q19_col].value_counts()
    
    # PRINT THE RESULTS
    print("-"*10)#Will print - 10 times
    print(f"Total respondents: {len(df_copy[q19_col].dropna())}")
    print("-"*10)#Will print - 10 times
    
    total_respondents = q19_counts.sum()
    for response, count in q19_counts.items():
        percentage = (count / total_respondents) * 100
        print(f"{response}: {count} respondents ({percentage:.1f}%)")
    
    # Key insight
    yes_count = q19_counts.get('Yes', 0)
    if yes_count > 0:
        yes_percentage = (yes_count / total_respondents) * 100
        print(f"\n KEY INSIGHT: {yes_percentage:.1f}% of respondents have avoided swimming due to lack of suitable modest options")
    
    plt.figure(figsize=(10, 6))
    
    # Defining our colour pallet to our US English call function 'color' for consistency. 
    colors = ['#FFB6C1', '#FFC0CB', '#D8BFD8', '#E6E6FA', '#DDA0DD']  # Soft pinks and purples
    
    bars = plt.barh(q19_counts.index, q19_counts.values, color=colors[:len(q19_counts)])
    
    plt.title('Q19: Avoided Swimming Due to Lack of Suitable Options', 
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Number of Respondents')
    
    # Add value labels at the end of each bar
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.5, bar.get_y() + bar.get_height()/2,
                f'{int(width)}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
else:
    print("Q19 column not found")
#%%
# DESIGN COMPOSITION DASHBOARD
print(" SWIMWEAR DESIGN COMPOSITION DASHBOARD")
print("-"*10)#Will print - 10 times

# 1. SETUP AND DATA PREPARATION
print("\n Preparing design-focused analysis...")

# Define design-related questions with clear categorisation
design_categories = {
    'MATERIAL_PREFERENCES': {
        'q_key': 'Q18',
        'title': 'Which material suits you best? (Select 2)',
        'plot_title': 'Preferred Material Types for Modest Swimwear',
        'category': 'Materials'
    },
    'DESIGN_FEATURES': {
        'q_key': 'Q16', 
        'title': 'What would you expect in terms of material design and aesthetic(visually) from modest swimwear. Please select all which apply.',
        'plot_title': 'Most Desired Design Features in Modest Swimwear',
        'category': 'Design Elements'
    },
    'COMPLEMENTARY_ITEMS': {
        'q_key': 'Q22',
        'title': 'Would you expect any of the following to be available for purchase alongside modest swimwear? (Select all that apply)',
        'plot_title': 'Expected Complementary Items with Modest Swimwear',
        'category': 'Accessories'
    }
}

# 2. DESIGN COMPOSITION ANALYSIS FUNCTION
def analyze_design_composition(data, design_dict):
    """Comprehensive analysis of swimwear design preferences"""
    
    results = {}
    
    for category_name, category_info in design_dict.items():
        print(f"\n{'-'*10}")
        print(f"ANALYSING: {category_info['category']}")
        print(f"{'-'*10}")
        
        try:
            # analyse the multi-choice question
            result_df = analyse_multi_choice(
                data, 
                category_info['title'], 
                category_info['plot_title'],
                top_n=15,
                figsize=(12, 8)
            )
            
            results[category_name] = {
                'data': result_df,
                'category': category_info['category'],
                'plot_title': category_info['plot_title']
            }
            
            # Additional insights
            total_respondents = len(data[category_info['title']].dropna())
            total_choices = result_df['Count'].sum()
            choices_per_person = total_choices / total_respondents if total_respondents > 0 else 0
            
            print(f" Total respondents: {total_respondents}")
            print(f" Total choices selected: {total_choices}")
            print(f" Average choices per person: {choices_per_person:.2f}")
            
            # Top 3 features
            top_3 = result_df.nlargest(3, 'Count')
            print(f" Top 3 preferences:")
            for i, (_, row) in enumerate(top_3.iterrows(), 1):
                print(f"   {i}. {row['Choice']}: {row['Count']} selections")
                
        except Exception as e:
            print(f" Error analysing {category_info['category']}: {e}")
            results[category_name] = None
    
    return results

# 3. RUN DESIGN ANALYSIS
print("\n analysing swimwear design composition...")
design_results = analyze_design_composition(df_copy, design_categories)

# 4. COMPREHENSIVE DESIGN INSIGHTS
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print(" COMPREHENSIVE DESIGN INSIGHTS")
print("-"*10)#Will print - 10 times

# Calculate overall participation in design questions
design_participation = {}
for category_name, category_info in design_categories.items():
    col_name = category_info['title']
    participation = len(df_copy[col_name].dropna())
    total = len(df_copy)
    design_participation[category_info['category']] = {
        'participants': participation,
        'participation_rate': (participation / total) * 100
    }

print("\n DESIGN QUESTION PARTICIPATION:")
for category, stats in design_participation.items():
    print(f"   {category}: {stats['participants']} respondents ({stats['participation_rate']:.1f}%)")

# 5. CROSS-CATEGORY DESIGN ANALYSIS
print("\n🔗 CROSS-CATEGORY DESIGN PREFERENCES:")

# Extract top preferences from each category
top_preferences = {}
for category_name, result in design_results.items():
    if result and not result['data'].empty:
        category = design_categories[category_name]['category']
        top_choice = result['data'].nlargest(1, 'Count')
        if not top_choice.empty:
            top_preferences[category] = {
                'preference': top_choice['Choice'].iloc[0],
                'count': top_choice['Count'].iloc[0],
                'percentage': (top_choice['Count'].iloc[0] / design_participation[category]['participants']) * 100
            }

print("\ TOP DESIGN PREFERENCES ACROSS CATEGORIES:")
for category, pref in top_preferences.items():
    print(f"   {category}: '{pref['preference']}' ({pref['count']} people, {pref['percentage']:.1f}%)")

# 6. DESIGN RECOMMENDATIONS
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print(" DESIGN RECOMMENDATIONS FOR BRANDS")
print("-"*10)#Will print - 10 times

# Generate actionable recommendations based on the data
recommendations = []

# Material recommendations
if 'MATERIAL_PREFERENCES' in design_results and design_results['MATERIAL_PREFERENCES']:
    material_data = design_results['MATERIAL_PREFERENCES']['data']
    if not material_data.empty:
        top_material = material_data.nlargest(1, 'Count')
        if not top_material.empty:
            recommendations.append(
                f"• PRIORITIZE {top_material['Choice'].iloc[0].upper()} materials as they are the most preferred"
            )

# Feature recommendations
if 'DESIGN_FEATURES' in design_results and design_results['DESIGN_FEATURES']:
    feature_data = design_results['DESIGN_FEATURES']['data']
    if not feature_data.empty:
        top_features = feature_data.nlargest(3, 'Count')
        feature_list = [row['Choice'] for _, row in top_features.iterrows()]
        recommendations.append(
                f"• INCORPORATE these top features: {', '.join(feature_list[:2])} and {feature_list[2]}"
            )

# Complementary items recommendations
if 'COMPLEMENTARY_ITEMS' in design_results and design_results['COMPLEMENTARY_ITEMS']:
    items_data = design_results['COMPLEMENTARY_ITEMS']['data']
    if not items_data.empty:
        top_item = items_data.nlargest(1, 'Count')
        if not top_item.empty:
            recommendations.append(
                f"• OFFER {top_item['Choice'].iloc[0]} as complementary items to enhance the swimwear experience"
            )

# Print recommendations
print("\n ACTIONABLE RECOMMENDATIONS:")
for i, rec in enumerate(recommendations, 1):
    print(f"   {i}. {rec}")

# 7. SAVE DESIGN INSIGHTS FOR REPORT
print("\n Saving design composition insights...")

# Create a summary DataFrame
design_summary = []
for category_name, result in design_results.items():
    if result and not result['data'].empty:
        category = design_categories[category_name]['category']
        for _, row in result['data'].iterrows():
            design_summary.append({
                'Category': category,
                'Preference': row['Choice'],
                'Count': row['Count'],
                'Percentage': (row['Count'] / design_participation[category]['participants']) * 100
            })

design_summary_df = pd.DataFrame(design_summary)
design_summary_df.to_csv('swimwear_design_composition.csv', index=False)
print(" Design composition data saved to 'swimwear_design_composition.csv'")

# 8. VISUALISATION OF OVERALL DESIGN PREFERENCES
print("\n Creating comprehensive design preference visualisation...")

# Combine all design preferences for overall analysis
all_design_preferences = []
for category_name, result in design_results.items():
    if result and not result['data'].empty:
        for _, row in result['data'].iterrows():
            all_design_preferences.append({
                'Feature': row['Choice'],
                'Count': row['Count'],
                'Category': design_categories[category_name]['category']
            })

if all_design_preferences:
    all_design_df = pd.DataFrame(all_design_preferences)
    top_10_design = all_design_df.nlargest(10, 'Count')
    
    plt.figure(figsize=(14, 8))
    colors = sns.color_palette("husl", len(top_10_design['Category'].unique()))
    color_map = dict(zip(top_10_design['Category'].unique(), colors))
    
    ax = sns.barplot(x='Count', y='Feature', hue='Category', data=top_10_design, 
                    palette=color_map, dodge=False)
    plt.title('Top 10 Swimwear Design Preferences Across All Categories', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Number of Selections', fontsize=12)
    plt.ylabel('Design Feature', fontsize=12)
    plt.legend(title='Category', title_fontsize=12, fontsize=11)
    
    # Add value labels
    for p in ax.patches:
        width = p.get_width()
        ax.text(width + 0.5, p.get_y() + p.get_height()/2., 
                f'{int(width)}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

print("\n DESIGN COMPOSITION ANALYSIS COMPLETE!")
print("-"*10)#Will print - 10 times
#%%

 
# ANALYSIS OF SIZING AND BODY TYPE QUESTIONS FROM DATAFRAME

# Download required NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

#  Initialise NLP tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Add custom stop words specific to this context
custom_stopwords = {
    'swimwear', 'modest', 'swim', 'wear', 'would', 'could', 'also', 'even', 
    'get', 'make', 'like', 'one', 'much', 'many', 'something', 'anything',
    'really', 'very', 'quite', 'well', 'good', 'great', 'need', 'want',
    'thing', 'things', 'brand', 'brands', 'size', 'sizing', 'option', 'options'
}
stop_words.update(custom_stopwords)

# Define domain-specific terms to preserve
domain_terms = {
    'fit', 'fitting', 'comfortable', 'comfort', 'inclusive', 'inclusivity',
    'diverse', 'diversity', 'body', 'types', 'apple', 'pear', 'hourglass',
    'rectangle', 'proportions', 'measurements', 'accurate', 'representation',
    'extended', 'sizes', 'petite', 'tall', 'plus', 'size', 'chart', 'guide',
    'consistent', 'vanity', 'sizing', 'standardized', 'custom', 'tailored',
    'adjustable', 'options', 'range', 'variety'
}

def advanced_text_processing(text):
    """
    Advanced text processing with domain-specific preservation
    """
    if pd.isna(text) or text == '':
        return ""
    
    text = str(text).lower()
    
    # Preserve domain-specific terms and negations
    text = re.sub(r'\b(not|no|don\'t|doesn\'t|isn\'t|aren\'t|wasn\'t|weren\'t)\s+(\w+)', r'not_\2', text)
    
    # Remove URLs, special characters, but preserve domain terms
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s\-\_]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize and process
    tokens = text.split()
    processed_tokens = []
    
    for token in tokens:
        # Preserve domain terms and negations
        if token in domain_terms or token.startswith('not_'):
            processed_tokens.append(token)
            continue
            
        # Remove stopwords
        if token in stop_words or len(token) < 3:
            continue
            
        # Lemmatize
        lemma = lemmatizer.lemmatize(token)
        processed_tokens.append(lemma)
    
    return ' '.join(processed_tokens)

 
# GET RESPONSES FROM DATAFRAME
 
q20_exact_name = 'Do you find the most available sizing e.g. 50-60 or S-L is appropriate and representative of body types?'
q21_exact_name = 'How would you describe your body type?'
q23_exact_name = 'In short, how can brands improve their sizing options.'

# Get the data using the exact names
q20_responses = df_copy[q20_exact_name].dropna()
q21_responses = df_copy[q21_exact_name].dropna() # Retrieving the body type data
q23_responses = df_copy[q23_exact_name].dropna()

print(f"Q20 column: '{q20_exact_name}'")
print(f"Q20 responses: {len(q20_responses)}")
print(f"\nQ21 column: '{q21_exact_name}'")
print(f"Q21 responses: {len(q21_responses)}")
print(f"\nQ23 column: '{q23_exact_name}'")
print(f"Q23 responses: {len(q23_responses)}")

# Check the actual unique answers for Q21 to confirm it's correct
print(f"\nQ21 Unique responses: {q21_responses.unique()}")
 
# CREATE visualisATIONS
 
# Set up the figure with subplots
fig = plt.figure(figsize=(20, 16))
fig.suptitle('Sizing and Body Type Analysis', fontsize=22, fontweight='bold', y=0.98)

# Define grid for subplots
gs = fig.add_gridspec(3, 2)

# Q20 Pie Chart
ax1 = fig.add_subplot(gs[0, 0])
if not q20_responses.empty:
    q20_counts = q20_responses.value_counts()
    colors = ['#66b3ff', '#ff9999', '#99ff99']
    wedges, texts, autotexts = ax1.pie(q20_counts.values, labels=q20_counts.index, autopct='%1.1f%%',
                                       colors=colors, startangle=90, shadow=True)
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax1.set_title('Q20: Is available sizing appropriate for body types?', fontsize=16, fontweight='bold')
else:
    ax1.text(0.5, 0.5, 'No data available for Q20', ha='center', va='center', fontsize=14)
    ax1.set_title('Q20: No data available', fontsize=16)

# Q21 Pie Chart
# Q21 Bar Chart (REPLACES the pie chart)
ax2 = fig.add_subplot(gs[0, 1])
if not q21_responses.empty:
    q21_counts = q21_responses.value_counts().sort_values(ascending=True) # Sort for better presentation
    
    # Create a horizontal bar chart
    colors = plt.cm.Set3(np.linspace(0, 1, len(q21_counts)))
    y_pos = np.arange(len(q21_counts))
    
    bars = ax2.barh(y_pos, q21_counts.values, color=colors)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(q21_counts.index)
    ax2.invert_yaxis()  # Puts the highest bar at the top
    ax2.set_xlabel('Number of Responses')
    ax2.set_title('Q21: Body Type Distribution', fontsize=16, fontweight='bold')
    
    # Add value labels to the end of each bar
    for i, v in enumerate(q21_counts.values):
        ax2.text(v + 0.5, i, str(v), va='center', fontweight='bold') # +0.5 adds a small space after the bar
    
else:
    ax2.text(0.5, 0.5, 'No data available for Q21', ha='center', va='center', fontsize=14)
    ax2.set_title('Q21: No data available', fontsize=16)

# Q23 Word Cloud
ax3 = fig.add_subplot(gs[1, :])
if not q23_responses.empty:
    # Process text for word cloud
    processed_responses = q23_responses.apply(advanced_text_processing)
    all_text = ' '.join(processed_responses)
    
    # Generate word cloud
    wordcloud = WordCloud(width=1000, height=600, background_color='white', 
                         colormap='viridis', max_words=100).generate(all_text)
    ax3.imshow(wordcloud, interpolation='bilinear')
    ax3.set_title('Q23: Word Cloud - How can brands improve sizing options?', fontsize=16, fontweight='bold')
    ax3.axis('off')
else:
    ax3.text(0.5, 0.5, 'No data available for Q23', ha='center', va='center', fontsize=14)
    ax3.set_title('Q23: No data available', fontsize=16)

# Q23 Sentiment Analysis
ax4 = fig.add_subplot(gs[2, 0])
if not q23_responses.empty:
    sentiments = []
    for response in q23_responses:
        blob = TextBlob(str(response))
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        sentiments.append(sentiment)
    
    sentiment_counts = pd.Series(sentiments).value_counts()
    colors = ['#6BCA8E', '#E6E6FA', '#FF6B6B']  # Green, Gray, Red
    
    wedges, texts, autotexts = ax4.pie(sentiment_counts.values, labels=sentiment_counts.index, 
                                      colors=colors, autopct='%1.1f%%', startangle=90)
    
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
    ax4.set_title('Q23: Sentiment Analysis of Responses', fontsize=16, fontweight='bold')
else:
    ax4.text(0.5, 0.5, 'No data available for sentiment analysis', ha='center', va='center', fontsize=14)
    ax4.set_title('Q23: Sentiment Analysis (No data)', fontsize=16)

# Q23 Top Suggestions
ax5 = fig.add_subplot(gs[2, 1])
if not q23_responses.empty:
    # Process text for analysis
    processed_responses = q23_responses.apply(advanced_text_processing)
    all_text = ' '.join(processed_responses)
    all_words = all_text.split() # Get a list of all words
    
    # 1. CREATE MEANINGFUL BIGRAMS (PHRASES)
    bigram_list = []
    for i in range(len(all_words) - 1):
        # Create phrases by joining two words with an underscore
        bigram = f"{all_words[i]}_{all_words[i+1]}"
        bigram_list.append(bigram)
    
    # 2. COMBINE SINGLE WORDS AND PHRASES FOR ANALYSIS
    all_terms = all_words + bigram_list
    term_freq = Counter(all_terms)
    
    # 3. FILTER: Remove short words and low-frequency terms
    meaningful_terms = {term: count for term, count in term_freq.items() 
                       if len(term) > 3 and count > 1} # Filter for longer phrases
    
    # 4. GETTING TOP PHRASES/WORDS (SEE VARIABLE EXPLORER TO FIND THESE)
    top_terms = dict(sorted(meaningful_terms.items(), key=lambda x: x[1], reverse=True)[:10])
    
    # Create horizontal bar chart
    colors = plt.cm.Set3(np.linspace(0, 1, len(top_terms)))
    y_pos = np.arange(len(top_terms))
    
    ax5.barh(y_pos, list(top_terms.values()), color=colors)
    ax5.set_yticks(y_pos)
    # Replace underscores with spaces for the labels (e.g., "plus_size" becomes "plus size")
    labels = [label.replace('_', ' ') for label in top_terms.keys()]
    ax5.set_yticklabels(labels)
    ax5.invert_yaxis()  # labels read top-to-bottom
    ax5.set_xlabel('Frequency')
    ax5.set_title('Q23: Top 10 Suggestions for Improving Sizing', fontsize=16, fontweight='bold')
    
    # Add value labels to bars
    for i, v in enumerate(top_terms.values()):
        ax5.text(v + 0.5, i, str(v), color='black', fontweight='bold', va='center')
else:
    ax5.text(0.5, 0.5, 'No data available for analysis', ha='center', va='center', fontsize=14)
    ax5.set_title('Q23: Top Suggestions (No data)', fontsize=16)
 
# DETAILED ANALYSIS REPORT
 

print("\n" + "-"*10)
print("DETAILED ANALYSIS REPORT: Sizing and Body Type Questions")
print("-"*10)#Will print - 10 times

# Q20 Analysis
if not q20_responses.empty:
    print(f"\n Q20: Is available sizing appropriate for body types?")
    print(f"   Total responses: {len(q20_responses)}")
    for response, count in q20_responses.value_counts().items():
        percentage = (count / len(q20_responses)) * 100
        print(f"   {response}: {count} responses ({percentage:.1f}%)")

# Q21 Analysis
if not q21_responses.empty:
    print(f"\n Q21: How would you describe your body type?")
    print(f"   Total responses: {len(q21_responses)}")
    for response, count in q21_responses.value_counts().items():
        percentage = (count / len(q21_responses)) * 100
        print(f"   {response}: {count} responses ({percentage:.1f}%)")

# Q23 Analysis
if not q23_responses.empty:
    print(f"\n Q23: How can brands improve their sizing options?")
    print(f"   Total responses: {len(q23_responses)}")
    print(f"   Average response length: {q23_responses.apply(lambda x: len(str(x).split())).mean():.1f} words")
    
    # Sentiment analysis
    sentiments = []
    for response in q23_responses:
        blob = TextBlob(str(response))
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        sentiments.append(sentiment)
    
    sentiment_counts = pd.Series(sentiments).value_counts()
    print(f"\n Sentiment Distribution:")
    for sentiment, count in sentiment_counts.items():
        percentage = (count / len(q23_responses)) * 100
        print(f"   {sentiment}: {count} responses ({percentage:.1f}%)")
    
    # Theme analysis
    themes = {
        'size_range': ['more sizes', 'extended sizes', 'plus sizes', 'size range', 'variety'],
        'fit_accuracy': ['better fit', 'accurate sizing', 'consistent sizing', 'true to size'],
        'inclusivity': ['inclusive', 'diverse bodies', 'all body types', 'different shapes'],
        'size_guide': ['size chart', 'measurements', 'guide', 'detailed sizing'],
        'customization': ['custom', 'tailored', 'adjustable', 'made to measure']
    }
    
    theme_counts = {theme: 0 for theme in themes.keys()}
    theme_examples = {theme: [] for theme in themes.keys()}
    
    for response in q23_responses:
        response_lower = str(response).lower()
        for theme, keywords in themes.items():
            if any(keyword in response_lower for keyword in keywords):
                theme_counts[theme] += 1
                if len(theme_examples[theme]) < 2:
                    theme_examples[theme].append(response[:100] + "..." if len(response) > 100 else response)
    
    print(f"\n Main Themes in Q23 Responses:")
    for theme, count in theme_counts.items():
        percentage = (count / len(q23_responses)) * 100
        print(f"   {theme.replace('_', ' ').title()}: {count} responses ({percentage:.1f}%)")
    
    print(f"\n KEY INSIGHTS:")
    if not q20_responses.empty:
        approval_rate = (q20_responses.value_counts().get('Yes', 0) / len(q20_responses)) * 100
        print(f"   1. Sizing approval rate: {approval_rate:.1f}%")
    
    if not q21_responses.empty:
        print(f"   2. Body type distribution: {', '.join([f'{k} ({v/len(q21_responses)*100:.1f}%)' for k, v in q21_responses.value_counts().items()])}")
    
    if not q23_responses.empty:
        print("   3. Top suggestions for improvement:")
        for word, count in list(top_words.items())[:5]:
            print(f"      - {word} (mentioned {count} times)")
    

    
    # Save detailed report
    with open('sizing_bodytype_detailed_analysis.txt', 'w', encoding='utf-8') as f:
        f.write("SIZING AND BODY TYPE ANALYSIS\n")
        f.write("-"*10 + "\n\n")
        
        if not q20_responses.empty:
            f.write("Q20: Is available sizing appropriate for body types?\n")
            f.write("-" * 50 + "\n")
            f.write(f"Total responses: {len(q20_responses)}\n")
            for response, count in q20_responses.value_counts().items():
                percentage = (count / len(q20_responses)) * 100
                f.write(f"{response}: {count} ({percentage:.1f}%)\n")
            f.write("\n")
        
        if not q21_responses.empty:
            f.write("Q21: How would you describe your body type?\n")
            f.write("-" * 50 + "\n")
            f.write(f"Total responses: {len(q21_responses)}\n")
            for response, count in q21_responses.value_counts().items():
                percentage = (count / len(q21_responses)) * 100
                f.write(f"{response}: {count} ({percentage:.1f}%)\n")
            f.write("\n")
        
        if not q23_responses.empty:
            f.write("Q23: How can brands improve their sizing options?\n")
            f.write("-" * 50 + "\n")
            f.write(f"Total responses: {len(q23_responses)}\n\n")
            
            f.write("Sentiment Analysis:\n")
            for sentiment, count in sentiment_counts.items():
                percentage = (count / len(q23_responses)) * 100
                f.write(f"{sentiment}: {count} ({percentage:.1f}%)\n")
            
            f.write("\nTheme Analysis:\n")
            for theme, count in theme_counts.items():
                percentage = (count / len(q23_responses)) * 100
                f.write(f"{theme.replace('_', ' ').title()}: {count} ({percentage:.1f}%)\n")
            
            f.write("\nTop Words:\n")
            for word, count in list(top_words.items())[:10]:
                f.write(f"{word}: {count}\n")
            
            f.write("\nTheme Examples:\n")
            for theme, examples in theme_examples.items():
                if examples:
                    f.write(f"\n{theme.replace('_', ' ').title()}:\n")
                    for example in examples:
                        f.write(f"  - {example}\n")
    
    print(f"\n Analysis complete! Files saved:")
    print(f"   - sizing_bodytype_analysis.png")
    print(f"   - sizing_bodytype_detailed_analysis.txt")

else:
    print("No responses found for analysis.")
#%%
#  Initialise tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Domain-specific keep words
modest_swimwear_keep_words = {
    'modest', 'swimwear', 'coverage', 'fit', 'sizing', 'price', 'cost', 'affordable',
    'quality', 'material', 'fabric', 'design', 'style', 'options', 'availability',
    'access', 'online', 'stores', 'local', 'try', 'fitting', 'comfort', 'durability',
    'performance', 'awrah', 'modesty', 'islamic', 'muslim', 'hijab', 'covering',
    'loose', 'tight', 'shape', 'body', 'water', 'swimming', 'pool', 'beach', 'petite',
    'plus', 'size', 'range', 'choice', 'variety', 'brand', 'brands', 'shop', 'shops',
    'buy', 'purchase', 'order', 'shipping', 'return', 'policy'
}

# Custom stopwords to remove
custom_stopwords = {
    'really', 'most', 'quite', 'much', 'many', 'also', 'like', 'get', 'make',
    'thing', 'things', 'something', 'anything', 'everything', 'nothing',
    'maybe', 'perhaps', 'probably', 'actually', 'normally', 'usually',
    'sometimes', 'often', 'always', 'never', 'just', 'even', 'still', 'already',
    'though', 'although', 'however', 'therefore', 'thus', 'hence', 'otherwise'
}

stop_words.update(custom_stopwords)

def advanced_text_cleaner(text):
    """Advanced text cleaning preserving meaningful context"""
    if pd.isna(text) or text == '':
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Preserve important phrases before removing punctuation
    text = re.sub(r'\b(not)\s+(\w+)', r'not_\2', text)  # Handle negations
    text = re.sub(r'\b(too)\s+(\w+)', r'too_\2', text)   # Handle "too" phrases
    text = re.sub(r'\b(no)\s+(\w+)', r'no_\2', text)     # Handle "no" phrases
    
    # Remove URLs, emails, and special characters
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s\-\_]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize with POS tagging
    try:
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
    except:
        # Fallback if POS tagging fails
        tokens = text.split()
        pos_tags = [(token, 'NN') for token in tokens]
    
    # Advanced filtering
    cleaned_tokens = []
    for word, tag in pos_tags:
        if (len(word) > 2 and 
            word not in stop_words and 
            (word in modest_swimwear_keep_words or 
             tag.startswith(('N', 'J', 'V')))):
            
            # Lemmatize based on POS tag
            if tag.startswith('V'):
                lemma = lemmatizer.lemmatize(word, pos='v')
            elif tag.startswith('J'):
                lemma = lemmatizer.lemmatize(word, pos='a')
            else:
                lemma = lemmatizer.lemmatize(word)
            
            cleaned_tokens.append(lemma)
    
    return ' '.join(cleaned_tokens)

# Test the advanced cleaner
test_texts = [
    "Im very short so most of the time they dont have a petite range which means that once i get into the water i have a fear of the swimwear actually falling down",
    "The price and also to make it serve its purpose",
    "Not available in local stores to try before buying"
]

print("Testing Advanced Text Cleaner:")
print("-"*10)#Will print - 10 times
for i, text in enumerate(test_texts, 1):
    cleaned = advanced_text_cleaner(text)
    print(f"Test {i}:")
    print(f"Original: {text}")
    print(f"Cleaned:  {cleaned}")
    print("-"*10)#Will print - 10 times 

print("\n Advanced text preprocessing ready!")

#%%
# 7.3 - Identify Q24 Column
print("Searching for Q24 column (biggest barrier to access)")

# Search for the barrier question column
q24_candidates = []
for col in df_copy.columns:
    col_lower = col.lower()
    if ('barrier' in col_lower or 'biggest' in col_lower) and 'access' in col_lower:
        q24_candidates.append(col)

if q24_candidates:
    q24_col = q24_candidates[0]
    print(f" Found Q24 column: {q24_col}")
else:
    print("Q24 column not found automatically. ")
    # Show potential text columns
    for i, col in enumerate(df_copy.columns):
        if df_copy[col].dtype == 'object' and not df_copy[col].dropna().empty:
            sample = df_copy[col].dropna().iloc[0]
            if len(str(sample)) > 30:
                print(f"Column {i}: {col}")
    
   
    q24_col = 'In your opinion, what is the biggest barrier to accessing modest swimwear that suits your needs?'
    print(f"Using: {q24_col}")

#%%
# 7.4 - analyse Q24: Biggest Barrier to Access
if q24_col in df_copy.columns:
    print(f" Analysing Q24: {q24_col}")
    
    # Get and clean responses
    original_responses = df_copy[q24_col].dropna()
    cleaned_responses = original_responses.apply(advanced_text_cleaner)
    
    # Word frequency analysis
    all_words = ' '.join(cleaned_responses).split()
    word_freq = Counter(all_words)
    
    print("\nTop 15 most frequent words:")
    for word, count in word_freq.most_common(15):
        print(f"{word:15}: {count}")
    
    # Create dashboard
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 14))
    
    # 1. Word Cloud
    meaningful_text = ' '.join([word for word in all_words if word in modest_swimwear_keep_words or word_freq[word] > 2])
    wordcloud = WordCloud(width=800, height=600, background_color='white', 
                         colormap='plasma', max_words=50).generate(meaningful_text)
    ax1.imshow(wordcloud, interpolation='bilinear')
    ax1.set_title('Q24: Key Terms in Barrier Responses', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # 2. Top Words
    top_words = word_freq.most_common(10)
    words, counts = zip(*top_words)
    ax2.barh(words, counts, color='#6B8EFF')
    ax2.set_title('Top 10 Most Frequent Words', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Frequency')
    for i, (word, count) in enumerate(top_words):
        ax2.text(count + 0.5, i, f'{count}', va='center', fontweight='bold')
    
    # 3. Theme Analysis
    themes = {
        'price_affordability': ['price', 'cost', 'expensive', 'affordable', 'money'],
        'sizing_fit': ['size', 'sizing', 'fit', 'petite', 'body', 'shape'],
        'availability_access': ['available', 'availability', 'access', 'online', 'stores'],
        'modesty_coverage': ['modest', 'modesty', 'coverage', 'awrah', 'covering']
    }
    
    theme_counts = {theme: 0 for theme in themes.keys()}
    for clean_text in cleaned_responses:
        clean_words = set(clean_text.split())
        for theme, keywords in themes.items():
            if any(keyword in clean_words for keyword in keywords):
                theme_counts[theme] += 1
    
    themes_sorted = dict(sorted(theme_counts.items(), key=lambda x: x[1], reverse=True))
    colors = ['#FF6B6B', '#FFA36B', '#6BCA8E', '#6B8EFF']
    bars = ax3.bar([t.replace('_', '\n').title() for t in themes_sorted.keys()], 
                  themes_sorted.values(), color=colors)
    ax3.set_title('Barrier Themes Frequency', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Number of Responses')
    for bar, count in zip(bars, themes_sorted.values()):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Response Length
    response_lengths = [len(str(response).split()) for response in original_responses]
    ax4.hist(response_lengths, bins=15, color='#B5EAD7', edgecolor='black', alpha=0.7)
    ax4.set_title('Response Length Distribution', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Words per Response')
    ax4.set_ylabel('Frequency')
    ax4.axvline(np.mean(response_lengths), color='red', linestyle='--', 
               label=f'Mean: {np.mean(response_lengths):.1f} words')
    ax4.legend()
    
    plt.suptitle('Q24 Analysis: Barriers to Modest Swimwear Access', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # Insights
    print(f"\n Q24 Total responses: {len(original_responses)}")
    print(f" Average response length: {np.mean(response_lengths):.1f} words")
    print("\n Main themes identified:")
    for theme, count in themes_sorted.items():
        percentage = (count / len(original_responses)) * 100
        print(f"  - {theme.replace('_', ' ').title()}: {count} responses ({percentage:.1f}%)")
        
else:
    print(f" Q24 column '{q24_col}' not found")
    
#%%
# 8.1 - Sentiment Analysis on Q24 Responses
print(" Performing Sentiment Analysis on Q24 Responses...")

def analyze_sentiment(text):
    """analyse sentiment of text response"""
    if pd.isna(text) or text == '':
        return None
    analysis = TextBlob(str(text))
    return analysis.sentiment.polarity  # -1 to 1 scale

# Calculate sentiment scores
df_copy['q24_sentiment'] = df_copy[q24_col].apply(analyze_sentiment)

# categorise sentiments
def sentiment_category(score):
    if score is None:
        return 'Neutral'
    elif score > 0.1:
        return 'Positive'
    elif score < -0.1:
        return 'Negative'
    else:
        return 'Neutral'

df_copy['q24_sentiment_category'] = df_copy['q24_sentiment'].apply(sentiment_category)

# analyse sentiment distribution
sentiment_counts = df_copy['q24_sentiment_category'].value_counts()

print("\nSentiment Distribution in Barrier Responses:")
print("-"*10)#Will print - 10 times
for sentiment, count in sentiment_counts.items():
    percentage = (count / sentiment_counts.sum()) * 100
    print(f"{sentiment:10}: {count:2} responses ({percentage:.1f}%)")

# visualise sentiment
plt.figure(figsize=(10, 6))
colors = ['#FF6B6B', '#E6E6FA', '#6BCA8E']  # Red, Lavender, Green
wedges, texts, autotexts = plt.pie(
    sentiment_counts.values,
    labels=sentiment_counts.index,
    colors=colors,
    autopct='%1.1f%%',
    startangle=90
)

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

plt.title('Sentiment Analysis of Barrier Responses', fontsize=16, fontweight='bold')
plt.show()

#%%
# Q25: Brand understanding of Muslim women's needs
print("\n Q25: Do Brands Understand Muslim Women's Needs?")
q25_col = [col for col in df_copy.columns if 'understand the needs' in col.lower() or 'awrah coverage' in col.lower()]
if q25_col:
    q25_col = q25_col[0]
    
    # Get responses
    q25_responses = df_copy[q25_col].dropna()
    
    # Text processing with stop words included
    all_text = ' '.join(q25_responses.astype(str))
    
    # Create word cloud with stop words included
    plt.figure(figsize=(12, 8))
    wordcloud = WordCloud(width=800, height=400, background_color='white', 
                         colormap='magma', max_words=50, 
                         stopwords=None).generate(all_text)  # No stop words removed
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Q25: Brand Understanding of Muslim Women\'s Needs\n', 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()
    
    # Sentiment analysis
    sentiments = []
    for response in q25_responses:
        blob = TextBlob(str(response))
        polarity = blob.sentiment.polarity
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"  
        else:
            sentiment = "Neutral"
        sentiments.append(sentiment)
    
    # Count sentiments
    sentiment_counts = pd.Series(sentiments).value_counts()
    
    # Create pie chart
    plt.figure(figsize=(10, 8))
    colors = ['#FFB6C1', '#D8BFD8', '#E6E6FA']  # Pink, purple, lavender
    wedges, texts, autotexts = plt.pie(sentiment_counts.values, 
                                      labels=sentiment_counts.index,
                                      colors=colors,
                                      autopct='%1.1f%%',
                                      startangle=90)
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    plt.title('Q25: Sentiment Analysis of Responses', fontsize=16, fontweight='bold')
    plt.show()
    
    # Print summary
    print(f"\n Total responses: {len(q25_responses)}")
    print(f"😊 Positive sentiment: {sentiment_counts.get('Positive', 0)}")
    print(f"😐 Neutral sentiment: {sentiment_counts.get('Neutral', 0)}")  
    print(f"😞 Negative sentiment: {sentiment_counts.get('Negative', 0)}")
    
    # Most common phrases analysis (including stop words)
    print(f"\n Most common phrases (including stop words):")
    # Simple phrase extraction
    words = all_text.lower().split()
    common_phrases = []
    for i in range(len(words)-1):
        phrase = f"{words[i]} {words[i+1]}"
        common_phrases.append(phrase)
    
    phrase_counts = Counter(common_phrases).most_common(10)
    for phrase, count in phrase_counts:
        print(f"  '{phrase}': {count}")
    
else:
    print("Q25 column not found")#
#%%
# 8.2 - Topic Modeling with LDA 

print(" Performing Topic Modeling on Q24 Responses...")

# Prepare text data for LDA
cleaned_texts = cleaned_responses.tolist()

# Create document-term matrix
vectorizer = CountVectorizer(max_features=100, stop_words='english')
dtm = vectorizer.fit_transform(cleaned_texts)

# Apply LDA
num_topics = 4  
lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
lda.fit(dtm)

# Display topics
print(f"\nDiscovered {num_topics} Topics:")
print("-"*10)#Will print - 10 times

feature_names = vectorizer.get_feature_names_out()
for topic_idx, topic in enumerate(lda.components_):
    top_words = [feature_names[i] for i in topic.argsort()[:-10 - 1:-1]]
    print(f"Topic {topic_idx + 1}: {', '.join(top_words)}")

# Assign dominant topic to each response
topic_results = lda.transform(dtm)
dominant_topics = topic_results.argmax(axis=1)

# Add topics to DataFrame
q24_analysis_df = pd.DataFrame({
    'original_response': original_responses,
    'cleaned_response': cleaned_responses,
    'dominant_topic': dominant_topics + 1,
    'sentiment_score': df_copy.loc[original_responses.index, 'q24_sentiment'],
    'sentiment_category': df_copy.loc[original_responses.index, 'q24_sentiment_category']
})

print(f"\nTopic Distribution:")
print(q24_analysis_df['dominant_topic'].value_counts().sort_index())

#%%
# 8.3 - visualise Topics and Sentiment
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Topic distribution
topic_counts = q24_analysis_df['dominant_topic'].value_counts().sort_index()
ax1.bar([f'Topic {i}' for i in topic_counts.index], topic_counts.values, 
        color=['#FF6B6B', '#6B8EFF', '#6BCA8E', '#FFA36B'])
ax1.set_title('Distribution of Discovered Topics', fontsize=14, fontweight='bold')
ax1.set_ylabel('Number of Responses')
for i, count in enumerate(topic_counts.values):
    ax1.text(i, count + 0.5, str(count), ha='center', va='bottom', fontweight='bold')

# Sentiment by topic
topic_sentiment = q24_analysis_df.groupby('dominant_topic')['sentiment_score'].mean()
ax2.bar([f'Topic {i}' for i in topic_sentiment.index], topic_sentiment.values,
        color=['#FF6B6B', '#6B8EFF', '#6BCA8E', '#FFA36B'])
ax2.set_title('Average Sentiment by Topic', fontsize=14, fontweight='bold')
ax2.set_ylabel('Average Sentiment Score (-1 to 1)')
ax2.axhline(0, color='black', linestyle='-', alpha=0.3)
for i, score in enumerate(topic_sentiment.values):
    ax2.text(i, score + 0.02, f'{score:.2f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()


#%%
# 8.3 - Define Text Columns 
print(" Identifying Text-based Questions...")

# Create a list of columns identified as 'text' from the question_type_map
text_columns = [col for col, q_type in column_type_map.items() if q_type == 'text']

print("Text columns identified:")
for i, col in enumerate(text_columns):
    print(f" {i+1}. {col}")
    
# 8.4 - analyse Other Important Text Questions
print(" Analysing Other Text Questions...")

# Identify other important text questions
important_text_questions = []
for col in text_columns:
    col_lower = col.lower()
    if ('improve' in col_lower or 'why' in col_lower or 'how' in col_lower or 
        'recommend' in col_lower or 'comment' in col_lower):
        important_text_questions.append(col)

print("Other important text questions to analyse:")
for col in important_text_questions:
    print(f" - {col}")

# Quick analysis of each important text question
for col in important_text_questions[:3]:  # analyse first 3 to start
    print(f"\n Quick Analysis of: {col}")
    responses = df_copy[col].dropna()
    print(f"Responses: {len(responses)}")
    
    if len(responses) > 0:
        # Clean responses
        cleaned = responses.apply(advanced_text_cleaner)
        
        # Word frequency
        all_words = ' '.join(cleaned).split()
        word_freq = Counter(all_words)
        
        print("Top 5 terms:")
        for word, count in word_freq.most_common(5):
            print(f"  {word}: {count}")
        
        # Quick sentiment
        sentiments = responses.apply(analyze_sentiment)
        avg_sentiment = sentiments.mean()
        print(f"Average sentiment: {avg_sentiment:.2f}")

#%%
# 8.5 - Save All Analysis Results
print(" Saving analysis results...")

# Save Q24 analysis
q24_analysis_df.to_csv('q24_detailed_analysis.csv', index=False)

# Save sentiment scores
sentiment_df = df_copy[['q24_sentiment', 'q24_sentiment_category']].copy()
sentiment_df.to_csv('sentiment_analysis.csv', index=False)

# Save topic model results
topic_summary = pd.DataFrame({
    'topic': range(1, num_topics + 1),
    'top_words': [', '.join([feature_names[i] for i in topic.argsort()[:-10 - 1:-1]]) 
                 for topic in lda.components_],
    'response_count': [sum(dominant_topics == i) for i in range(num_topics)]
})
topic_summary.to_csv('topic_modeling_results.csv', index=False)

print(" All analysis results saved successfully!")
print("\n Summary of Analysis Completed:")
print("-"*10)#Will print - 10 times
print(f"• Sentiment analysis: {len(original_responses)} responses")
print(f"• Topic modeling: {num_topics} topics discovered") 
print(f"• Files saved: q24_detailed_analysis.csv, sentiment_analysis.csv, topic_modeling_results.csv")

#%%
#This analysis compares visualises and provides context to consumers purchase frequency, wear frequency and explains the reasons why.
# COMBINED DASHBOARD: Purchase vs Wearing Frequency with Reasons
print("\n COMPREHENSIVE DASHBOARD: Purchase vs Wearing Frequency with Reasons")
print("-"*10)

# Create a 2x2 subplot layout
fig, ((ax2, ax3), (ax4, ax5)) = plt.subplots(2, 2, figsize=(16, 14))

# Removes inital Q10 individual visualisation (first subplot)- Was already visualised can refer to figure of original rather than 
#re visualising
fig.delaxes(ax2)  # This completely removes the first subplot as initally we visualised question 10 here due to its shared topic with these questions however as already
#visualised we will not include it here.

# Q27: Frequency of WEARING modest swimwear (Top left)

q27_col = 'How often do you wear modest swimwear?'  # Replace with actual column name
q27_counts = df_copy[q27_col].value_counts()

# Use data-driven ordering instead of hardcoded order
q27_counts = q27_counts.sort_values(ascending=False)

# Dynamic color palette based on number of categories
colors_wearing = plt.cm.Set3(np.linspace(0, 1, len(q27_counts)))

bars2 = ax4.bar(q27_counts.index, q27_counts.values, color=colors_wearing)

ax4.set_title('Q27: How Often Do You WEAR Modest Swimwear?', 
              fontsize=14, fontweight='bold', pad=15)
ax4.set_xlabel('Wearing Frequency', fontsize=11, fontweight='bold')
ax4.set_ylabel('Number of Respondents', fontsize=11, fontweight='bold')
ax4.tick_params(axis='x', rotation=45)

# Add value labels
for bar in bars2:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.3,
            f'{int(height)}', ha='center', va='bottom', fontweight='bold', fontsize=10)

# Q28: Why/why not wear swimwear (Bottom left - Word Cloud) 

# Stopwords (NLTK + domain-specific)
custom_stopwords = set(stopwords.words('english'))
custom_stopwords.update([
    "swimming", "swim", "holiday", "holidays", "wear", "wearing",
    "use", "used", "using", "would", "could", "also", "often",
    "really", "much", "usually", "lol", "etc", "due", "around",
    "like", "one", "get", "going", "go", "year", "years", "last", "time"
])

# Common filler phrases to remove
custom_phrases = [
    "i don't", "i do not", "i only", "i just", "i have", "i haven't",
    "i will", "i'll", "i", "only when", "only if", "when i", "when it's",
    "because i", "as i", "so i", "so it's"
]

# Lemmatizer
lemmatizer = WordNetLemmatizer()

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}0-9]", " ", text)
    for phrase in custom_phrases:
        text = text.replace(phrase, " ")
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens
              if word not in custom_stopwords and len(word) > 2]
    return " ".join(tokens)

# Simple AI heuristic for naming themes
def name_theme(top_words):
    words = set(top_words)
    if {"modest", "comfortable", "fit"} & words:
        return "Comfort & Modesty"
    elif {"opportunity", "accessible", "afford"} & words:
        return "Access & Availability"
    elif {"religion", "awrah", "immodest"} & words:
        return "Cultural & Religious"
    elif {"rarely", "occasionally", "time"} & words:
        return "Frequency & Occasions"
    else:
        return "Other Factors"

# Q28: Reasons for wearing / not wearing ( Analysis + Word Cloud)
q28_col = [col for col in df_copy.columns if 'why/why not' in col.lower()]
if q28_col:
    q28_col = q28_col[0]  # use actual column name
    q28_responses = df_copy[q28_col].dropna()

    if not q28_responses.empty:
        # Preprocess all responses
        cleaned_responses = [preprocess_text(str(r)) for r in q28_responses]

        # 1. Word Frequencies
        all_tokens = " ".join(cleaned_responses).split()
        word_freq = Counter(all_tokens)
        print("\n Top 15 Words in Q28 Responses (after cleaning):")
        for word, freq in word_freq.most_common(15):
            print(f"{word}: {freq}")

        # 2. Automatic Theme Extraction (LDA) 
        vectorizer = CountVectorizer(max_df=0.95, min_df=2, stop_words='english')
        X = vectorizer.fit_transform(cleaned_responses)
        lda = LatentDirichletAllocation(n_components=4, random_state=42)
        lda.fit(X)

        feature_names = vectorizer.get_feature_names_out()

        print("\n Automatic Themes with Labels:")
        theme_labels = []
        for idx, topic in enumerate(lda.components_):
            top_words = [feature_names[i] for i in topic.argsort()[-7:][::-1]]
            theme_name = name_theme(top_words)
            theme_labels.append(theme_name)
            print(f"Theme {idx+1} ({theme_name}): {', '.join(top_words)}")

        # Assign each response to a dominant theme
        doc_topics = lda.transform(X)
        dominant_themes = doc_topics.argmax(axis=1)

        # Print sample responses by theme
        print("\n Sample Responses by Theme:")
        for theme_id, theme_name in enumerate(theme_labels):
            print(f"\nTheme {theme_id+1}: {theme_name}")
            theme_responses = [resp for resp, t in zip(q28_responses, dominant_themes) if t == theme_id]
            for sample in theme_responses[:3]:  # first 3 per theme
                print(f" - {sample}")

        # 3. Word Cloud visualiseation 
        q28_cleaned_text = " ".join(cleaned_responses)
        wordcloud = WordCloud(width=600, height=400, background_color='white',
                              colormap='Pastel1', max_words=50).generate(q28_cleaned_text)
        ax3.imshow(wordcloud, interpolation='bilinear')
        ax3.set_title('Q28: Reasons for Wearing/Not Wearing (Themes)',
                      fontsize=14, fontweight='bold', pad=15)
        ax3.axis('off')
        plt.tight_layout()
        
        
    else:
        ax3.text(0.5, 0.5, 'No responses available for Q28',
                ha='center', va='center', transform=ax3.transAxes, fontsize=11)
        ax3.axis('off')
        
#Debugging method incase column cannot be found. May indicate incorrect referrence to the column name

# COMPARISON: Purchase (Q10) vs Wearing Frequency (Q27) (Bottom right - now ax5)
# First get Q10 data for comparison
q10_col = [col for col in df_copy.columns if 'how often' in col.lower() and 'purchase' in col.lower() and 'swimwear' in col.lower()]
if not q10_col:
    q10_col = [col for col in df_copy.columns if 'purchase' in col.lower() and 'swimwear' in col.lower()]

if q10_col and q27_col:
    q10_col = q10_col[0]
    q10_counts = df_copy[q10_col].value_counts()
    
    # Create comparison data - we need to align the categories
    # Since Q10 and Q27 have different categories, we'll use the intersection
    common_categories = list(set(q10_counts.index) & set(q27_counts.index))
    
    # Create comparison data
    comparison_data = pd.DataFrame({
        'Frequency': common_categories * 2,
        'Count': [q10_counts.get(freq, 0) for freq in common_categories] + 
                 [q27_counts.get(freq, 0) for freq in common_categories],
        'Type': ['Purchase (Q10)'] * len(common_categories) + ['Wearing (Q27)'] * len(common_categories)
    })
    
    # Plot comparison
    x = np.arange(len(common_categories))
    width = 0.35
    
    # Pastel colors for Comparison chart bars (Purchase vs Wearing)
    color_purchase_bar = '#A1C6EA'   # Pastel blue for Purchase
    color_wearing_bar = '#F4B6C2'    # Pastel pink for Wearing

    bars3 = ax5.bar(x - width/2, [q10_counts.get(freq, 0) for freq in common_categories], 
                width, label='Purchase (Q10)', color=color_purchase_bar, alpha=0.8)
    bars4 = ax5.bar(x + width/2, [q27_counts.get(freq, 0) for freq in common_categories], 
                width, label='Wearing (Q27)', color=color_wearing_bar, alpha=0.8)
    
    ax5.set_title('Comparison: Purchase vs Wearing Frequency', 
                  fontsize=14, fontweight='bold', pad=15)
    ax5.set_xlabel('Frequency', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Number of Respondents', fontsize=11, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels(common_categories, rotation=45)
    ax5.legend()
    
    # Add value labels
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax5.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                        f'{int(height)}', ha='center', va='bottom', fontweight='bold', fontsize=9)
else:
    ax5.text(0.5, 0.5, 'Purchase/Wearing data not available for comparison', 
            ha='center', va='center', transform=ax5.transAxes, fontsize=11)
    ax5.axis('off')

plt.tight_layout()
plt.savefig('purchase_vs_wearing_dashboard.png', dpi=300, bbox_inches='tight')
plt.show() #Debugging method incase column cannot be found, may indicate unclean data from trailing spaces or case sensitivity.

# PRINT COMPREHENSIVE SUMMARY STATISTICS
print("\n" + "-"*10)
print(" COMPREHENSIVE FREQUENCY ANALYSIS: PURCHASE (Q10) vs WEARING (Q27)")
print("-"*10)

# Q10 Analysis
if q10_col:
    total_purchase = q10_counts.sum()
    print(f"\nQ10 PURCHASE FREQUENCY (Total: {total_purchase} respondents):")
    print("-"*10)
    for freq, count in q10_counts.items():
        if count > 0:
            percentage = (count / total_purchase) * 100
            print(f"{freq}: {count} respondents ({percentage:.1f}%)")

# Q27 Analysis
if q27_col:
    total_wearing = q27_counts.sum()
    print(f"\nQ27 WEARING FREQUENCY (Total: {total_wearing} respondents):")
    print("-"*10)
    for freq, count in q27_counts.items():
        if count > 0:
            percentage = (count / total_wearing) * 100
            print(f"{freq}: {count} respondents ({percentage:.1f}%)")

# Comparative Insights
if q10_col and q27_col:
    print(f"\nCOMPARATIVE INSIGHTS:")
    print("-"*10)
    
    # Never purchase vs never wear
    never_purchase = q10_counts.get('Never', 0)
    never_wear = q27_counts.get('Never', 0)
    
    print(f"• Never purchase: {never_purchase} vs Never wear: {never_wear}")
    
    # Seasonal patterns
    seasonal_purchase = q10_counts.get('Seasonally', 0)
    seasonal_wear = q27_counts.get('Seasonal', 0)
    
    print(f"• Seasonal purchase: {seasonal_purchase} vs Seasonal wear: {seasonal_wear}")
    
    # Calculate usage ratio (wear/purchase)
    if total_purchase > 0:
        usage_ratio = total_wearing / total_purchase
        print(f"• Overall usage ratio (wear/purchase): {usage_ratio:.2f}")

print(f"\nComprehensive dashboard saved as 'purchase_vs_wearing_dashboard.png'")

#%%
print(df_copy.columns.tolist())
#%%
#It was noted by the author that Q10 and Q26 are duplicates. Therefore here we drop column 26 as due to its repetition it was no longer needed and had lower response rate.
#This is due to the slight differentiation between the column names
#Therefore we will directly drop the column by first checking the column names
print(df_copy.columns.tolist())
#Question 26 is reffered to as How frequently do you purchase modest swimwear?on the microsoft forms but as it is a likert scale question it displays in tolist by the likert question 'I purchase..' 
#Therefore we will print the results for this to cross validate
# Identify Q26 column with 'I purchase..' in the title
q26_col = None
for col in df_copy.columns:
    if 'i purchase' in col.lower():
        q26_col = col
        break

# If not found, try alternative patterns
if q26_col is None:
    q26_candidates = [col for col in df_copy.columns if 'purchase' in col.lower() and 'likert' in col.lower()]
    if q26_candidates:
        q26_col = q26_candidates[0]

# Print the column name and values
if q26_col:
    print(f"Found Q26 column: {q26_col}")
    print("Value counts for Q26:")
    print(df_copy[q26_col].value_counts(dropna=False))
    print("\nSample of responses:")
    print(df_copy[q26_col].head(10))
else:
    print("Q26 column with 'I purchase..' not found.")
    print("All columns in DataFrame:")
    for i, col in enumerate(df_copy.columns):
        print(f"{i}: {col}")

#As it is confirmed (103 vs 102  with one NaN responses for this question we now drop)
# Drop Q26 column if it exists
if q26_col:
    df_copy.drop(columns=[q26_col], inplace=True)
    print(f"Dropped column: {q26_col}")
else:
    print("No Q26 column to drop.")
#%%

#Dashboard for Modest Fashion Returns Policy Survey (Q29, Q30, Q31)

# Set the visual style
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'DejaVu Sans'

# 1. FIND AND EXTRACT Q29 DATA
print(" Searching for Q29 columns...")

# Look for columns related to the Q29 question, the script could not properly identify column 29 and kept identifying different sections therefore we had to locate thhe column by specifically inputting option choices in the original questionaire.
q29_patterns = [
    'how frequently', 'no returns policy', 'returns policy', 
    'frequently', 'modest fashion', 'purchased'
]

q29_cols = []
for col in df_copy.columns:
    col_lower = str(col).lower()
    if any(pattern in col_lower for pattern in q29_patterns):
        q29_cols.append(col)

if not q29_cols:
    # If still not found, show all columns to help identify
    print("All available columns:")
    for col in df_copy.columns:
        print(f"  - {col}")


# Search for columns that contain the Likert scale responses
likert_levels = ['Always', 'Often', 'Rarely', 'Never']
likert_cols = []

for col in df_copy.columns:
    unique_vals = df_copy[col].dropna().unique()
    # Check if this column contains Likert scale responses
    if any(str(val).capitalize() in likert_levels for val in unique_vals if pd.notna(val)):
        likert_cols.append(col)

if likert_cols:
    print(f"Found Likert scale columns (likely Q29): {likert_cols}")
    
    # Extract data from these columns
    data_q29 = {}
    product_names = {}
    
    for col in likert_cols:
        responses = df_copy[col].dropna()
        if not responses.empty:
            # Count responses for each Likert level
            response_counts = responses.value_counts().reindex(likert_levels, fill_value=0)
            
            # Try to identify product type from column name
            col_name = str(col).lower()
            if any(term in col_name for term in ['swim', 'bathing', 'beach']):
                product_name = 'Modest swimwear'
            elif any(term in col_name for term in ['everyday', 'daily', 'regular', 'thobe', 'abaya', 'jilbab']):
                product_name = 'Everyday wear'
            elif any(term in col_name for term in ['sport', 'active', 'gym', 'exercise']):
                product_name = 'Activewear'
            elif any(term in col_name for term in ['formal', 'occasion', 'event', 'party']):
                product_name = 'Formal wear'
            else:
                product_name = col  # Use column name as fallback
                
            data_q29[product_name] = response_counts.values
            product_names[col] = product_name
    
    if data_q29:
        df_q29 = pd.DataFrame(data_q29, index=likert_levels)
        df_q29_pct = (df_q29 / df_q29.sum() * 100).round(1)
        print(" Q29 data extracted successfully")
        print(f"Q29 Response counts:\n{df_q29}")
        
else:
    print(" No Likert scale columns found for Q29")


# 2. FIND AND EXTRACT Q30 DATA
print("\n Searching for Q30 column...")
q30_cols = [col for col in df_copy.columns if 'how does this affect your purchasing' in col.lower()]

if not q30_cols:
    q30_cols = [col for col in df_copy.columns if any(term in col.lower() for term in ['affect purchasing', 'purchasing affect'])]

if q30_cols:
    q30_col = q30_cols[0]
    print(f"Found Q30 column: {q30_col}")
    q30_responses = df_copy[q30_col].dropna()
    print(f"Q30 has {len(q30_responses)} responses")
else:
    print(" Q30 column not found")
    q30_col = None
    q30_responses = pd.Series([])

# 3. FIND AND EXTRACT Q31 DATA
print("\n Searching for Q31 column...")
q31_cols = [col for col in df_copy.columns if 'how does this affect your choice to purchase from a brand' in col.lower()]

if not q31_cols:
    q31_cols = [col for col in df_copy.columns if any(term in col.lower() for term in ['choice to purchase', 'purchase from brand', 'brand purchase'])]

if q31_cols:
    q31_col = q31_cols[0]
    print(f"Found Q31 column: {q31_col}")
    
    # Get the actual responses
    q31_responses = df_copy[q31_col].dropna()
    print(f"Q31 has {len(q31_responses)} responses")
    
    # Count the actual responses
    response_counts = q31_responses.value_counts()
    
    # Use the actual response text as labels
    options_q31 = response_counts.index.tolist()
    q31_counts = response_counts.values.tolist()
    
    df_q31 = pd.DataFrame({'Response': options_q31, 'Count': q31_counts})
    df_q31['Percentage'] = (df_q31['Count'] / df_q31['Count'].sum() * 100).round(1)
    print(" Q31 data extracted successfully")
    
else:
    print(" Q31 column not found")
    df_q31 = pd.DataFrame({
        'Response': ["No data available"],
        'Count': [1],
        'Percentage': [100]
    })

# 4. CREATE THE DASHBOARD
fig = plt.figure(figsize=(20, 16))
fig.suptitle('Modest Fashion: Impact of No-Returns Policies on Purchasing Behavior', 
             fontsize=18, fontweight='bold', y=0.98)

# Define colors
pastel_palette = sns.color_palette("pastel")
likert_colors = [pastel_palette[0], pastel_palette[2], pastel_palette[1], pastel_palette[3]]

# --- PANEL 1: Q29 Stacked Bar Chart ---
ax1 = plt.subplot2grid((2, 2), (0, 0), colspan=1)
categories = df_q29_pct.columns.tolist()

if not df_q29_pct.empty and df_q29_pct.sum().sum() > 0:
    bottom_values = pd.Series([0] * len(categories), index=categories)

    for i, level in enumerate(likert_levels):
        ax1.barh(categories, df_q29_pct.loc[level], left=bottom_values, label=level, color=likert_colors[i])
        bottom_values += df_q29_pct.loc[level]

    ax1.set_xlabel('Percentage of Respondents (%)', fontsize=12)
    ax1.set_title('Q29: Frequency of No-Returns Policies Encountered', fontsize=14, fontweight='bold', pad=15)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Frequency')
    ax1.set_xlim(0, 100)

    # Add value labels
    for i, category in enumerate(categories):
        accumulated_value = 0
        for level in likert_levels:
            value = df_q29_pct.loc[level, category]
            if value > 5:
                ax1.text(accumulated_value + value/2, i, f'{value}%', 
                        ha='center', va='center', color='black', fontweight='bold', fontsize=10)
            accumulated_value += value
else:
    ax1.text(0.5, 0.5, 'Q29 data not available\nor insufficient responses', 
             ha='center', va='center', transform=ax1.transAxes, fontsize=12)
    ax1.set_title('Q29: Data Not Available', fontsize=14, fontweight='bold')
    ax1.axis('off')

# --- PANEL 2: Q31 Pie Chart ---
ax2 = plt.subplot2grid((2, 2), (0, 1), colspan=1)
if not df_q31.empty and df_q31['Count'].sum() > 0:
    # Use actual response text for labels (truncate if too long)
    labels = [f"{resp[:20]}..." if len(str(resp)) > 20 else str(resp) for resp in df_q31['Response']]
    
    wedges, texts, autotexts = ax2.pie(df_q31['Count'], labels=labels, autopct='%1.1f%%',
                                      colors=pastel_palette[:len(df_q31)], startangle=90)
    ax2.set_title('Q31: Impact on Brand Purchase Decisions', fontsize=14, fontweight='bold', pad=15)
    
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
else:
    ax2.text(0.5, 0.5, 'Q31 data not available\nor insufficient responses', 
             ha='center', va='center', transform=ax2.transAxes, fontsize=12)
    ax2.set_title('Q31: Data Not Available', fontsize=14, fontweight='bold')
    ax2.axis('off')

#  PANEL 3: Q30 Word Cloud 
ax3 = plt.subplot2grid((2, 2), (1, 0), colspan=2)

if not q30_responses.empty:
    q30_text = ' '.join(str(response) for response in q30_responses)
    wordcloud = WordCloud(width=1000, height=500, background_color='white', 
                         colormap='viridis', max_words=100).generate(q30_text)

    ax3.imshow(wordcloud, interpolation='bilinear')
    ax3.axis('off')
    ax3.set_title(f'Q30: How No-Returns Policies Affect Purchasing (n={len(q30_responses)})', 
                 fontsize=14, fontweight='bold', pad=20)
else:
    ax3.text(0.5, 0.5, 'Q30 data not available\nor insufficient responses', 
             ha='center', va='center', transform=ax3.transAxes, fontsize=12)
    ax3.set_title('Q30: Data Not Available', fontsize=14, fontweight='bold')
    ax3.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# 5. PRINT DATA SUMMARY
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print("DATA SUMMARY")
print("-"*10)#Will print - 10 times

print(f"\n Q29 - Frequency of No-Returns Policies:")
print("-"*10)#Will print - 10 times
for category in df_q29.columns:
    print(f"\n{category}:")
    for level in likert_levels:
        count = df_q29.loc[level, category]
        percentage = df_q29_pct.loc[level, category]
        if count > 0:
            print(f"  {level}: {count} responses ({percentage}%)")

print(f"\n Q31 - Purchase Decision Impact:")
print("-"*10)#Will print - 10 times
for _, row in df_q31.iterrows():
    print(f"  {row['Response']}: {row['Count']} responses ({row['Percentage']}%)")

print(f"\n Q30 - Text Responses:")
print("-"*10)#Will print - 10 times" * 40)
print(f"  Total responses: {len(q30_responses)}")
if not q30_responses.empty:
    print(f"  Sample responses:")
    for i, response in enumerate(q30_responses.head(3)):
        print(f"    {i+1}. {response[:100]}...")
#%%
# 9.1 - Prepare Data for Correlation Analysis
print(" Preparing data for correlation analysis...")

# First, let's ensure we have the necessary demographic columns
demographic_cols = []
for col in df_copy.columns:
    col_lower = col.lower()
    if ('age' in col_lower or 'income' in col_lower or 'religious' in col_lower or 
        'ethnic' in col_lower or 'background' in col_lower):
        demographic_cols.append(col)

print("Available demographic columns:")
for col in demographic_cols:
    print(f" - {col}")

# Create a copy for analysis
analysis_df = df_copy.copy()

# Ensure we have the sentiment data
if 'q24_sentiment' not in analysis_df.columns:
    print(" Sentiment data not found. Running sentiment analysis...")
    
    def analyze_sentiment(text):
        """analyse sentiment of text response"""
        if pd.isna(text) or text == '':
            return None
        analysis = TextBlob(str(text))
        return analysis.sentiment.polarity
    
    analysis_df['q24_sentiment'] = analysis_df[q24_col].apply(analyze_sentiment)

# Add topic data if available from previous analysis
if 'q24_analysis_df' in locals() and 'dominant_topic' in q24_analysis_df.columns:
    analysis_df = analysis_df.merge(
        q24_analysis_df[['dominant_topic']], 
        left_index=True, 
        right_index=True, 
        how='left'
    )
    print(" Topic data merged successfully!")

#%%
# 9.2 - Properly Encode Categorical Variables
print(" Properly encoding categorical variables...")

def safe_encode_ordinal(series, order):
    """Safely encode ordinal variables with logical order"""
    mapping = {val: i for i, val in enumerate(order)}
    return series.map(mapping)

# Encode key demographic variables with logical order
encoding_info = {}

# Age encoding
age_col = [col for col in demographic_cols if 'age' in col.lower()]
if age_col:
    age_col = age_col[0]
    age_order = ['18-24', '25-34', '35-44', '45-54', '55-64']
    analysis_df['age_encoded'] = safe_encode_ordinal(analysis_df[age_col], age_order)
    encoding_info['age_encoded'] = f"Original: {age_col}, Order: {age_order}"

# Income encoding  
income_col = [col for col in demographic_cols if 'income' in col.lower()]
if income_col:
    income_col = income_col[0]
    income_order = ['Under £1,000', '£1,000–£1,999', '£2,000–£2,999', 
                   '£3,000–£4,000', 'Over £4,000', 'Prefer not to say']
    analysis_df['income_encoded'] = safe_encode_ordinal(analysis_df[income_col], income_order)
    encoding_info['income_encoded'] = f"Original: {income_col}, Order: {income_order}"

# Religious observance encoding
religious_col = [col for col in demographic_cols if 'religious' in col.lower()]
if religious_col:
    religious_col = religious_col[0]
    religious_order = ['Not very observant', 'Observant', 'Very observant', 'Prefer not to say']
    analysis_df['religious_encoded'] = safe_encode_ordinal(analysis_df[religious_col], religious_order)
    encoding_info['religious_encoded'] = f"Original: {religious_col}, Order: {religious_order}"

print("Encoding completed:")
for encoded_col, info in encoding_info.items():
    print(f" - {encoded_col}: {info}")
#%%
# 9.3 - Focused Correlation Analysis
print(" Performing focused correlation analysis...")

# Select key variables for correlation
key_variables = ['q24_sentiment']  # Main outcome variable

# Add encoded demographics
encoded_demos = [col for col in analysis_df.columns if '_encoded' in col]
key_variables.extend(encoded_demos[:3])  # Add up to 3 encoded demographics

# Add composite scores if available
composite_scores = [col for col in analysis_df.columns if '_score' in col and 'encoded' not in col]
key_variables.extend(composite_scores[:2])  # Add up to 2 composite scores

# Add topic if available
if 'dominant_topic' in analysis_df.columns:
    key_variables.append('dominant_topic')

print("Selected variables for correlation analysis:")
for var in key_variables:
    print(f" - {var}")

# Create clean dataset for correlation
corr_data = analysis_df[key_variables].dropna()
print(f"Clean data points available: {len(corr_data)}")

if len(corr_data) > 10:
    # Calculate correlation matrix
    corr_matrix = corr_data.corr()
    
    # Create clean correlation heatmap
    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, 
                mask=mask,
                annot=True, 
                cmap='RdBu_r', 
                center=0,
                square=True,
                fmt='.2f',
                cbar_kws={'shrink': 0.8},
                annot_kws={'size': 11, 'weight': 'bold'},
                linewidths=0.5)
    
    plt.title('Correlation Analysis: Key Variables', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    #%%
    # 9.4 - Top Correlation Insights
    print(" Top Correlation Insights:")
    print("-"*10)#Will print - 10 times
    
    # Get strongest correlations
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if not np.isnan(corr_matrix.iloc[i, j]):
                corr_pairs.append((
                    corr_matrix.columns[i], 
                    corr_matrix.columns[j], 
                    abs(corr_matrix.iloc[i, j])
                ))
    
    corr_pairs.sort(key=lambda x: x[2], reverse=True)
    
    print("Strongest correlations found:")
    for i, (var1, var2, strength) in enumerate(corr_pairs[:8], 1):
        actual_corr = corr_matrix.loc[var1, var2]
        print(f"{i:2d}. {var1:20} ↔ {var2:20}: {actual_corr:6.3f}")
    
#%%
# 9.5 - Statistical Significance Testing

print("\n Statistical Significance:")
print("-"*10)#Will print - 10 times

for var1, var2, strength in corr_pairs[:5]:
    if strength > 0.1:  # Only test meaningful correlations
        clean_data = corr_data[[var1, var2]].dropna()
        if len(clean_data) > 10:
            corr_coef, p_value = pearsonr(clean_data[var1], clean_data[var2])
            sig_stars = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            print(f"{var1:15} ↔ {var2:15}: r = {corr_coef:.3f} (p = {p_value:.4f}) {sig_stars}")


#%%
# 9.6 - Demographic Group Analysis
print("\n Analysing Sentiment by Demographic Groups")

# analyse sentiment by original demographic categories
demographic_vars = []
for col in demographic_cols:
    if analysis_df[col].nunique() <= 6:  # Number of the top demographic categories as seen in demographic profile of muslimahs dashboard
        demographic_vars.append(col)     #as these could be considered as the most representative of responses by the number of responses for each demographic there are.

if demographic_vars:
    n_vars = min(3, len(demographic_vars))
    fig, axes = plt.subplots(1, n_vars, figsize=(9 * n_vars, 12))
    
    if n_vars == 1:
        axes = [axes]
    
    for i, demo_var in enumerate(demographic_vars[:n_vars]):
        # Calculate group statistics
        group_stats = analysis_df.groupby(demo_var)['q24_sentiment'].agg([
            'mean', 'count', 'std', 'sem'
        ]).dropna()
        
        # Create bar plot with error bars
        x_pos = range(len(group_stats))
        bars = axes[i].bar(x_pos, group_stats['mean'], 
                          yerr=group_stats['sem'], 
                          capsize=5, alpha=0.7,
                          color=sns.color_palette("viridis", len(group_stats)))
        
        axes[i].set_title(f'Sentiment by {demo_var}', fontsize=14, fontweight='bold')
        axes[i].set_ylabel('Average Sentiment Score')
        axes[i].set_xticks(x_pos)
        axes[i].set_xticklabels(group_stats.index, rotation=45, ha='right')
        axes[i].axhline(y=0, color='red', linestyle='--', alpha=0.7)
        
        # Add value labels
        for j, (idx, row) in enumerate(group_stats.iterrows()):
            axes[i].text(j, row['mean'] + (0.03 if row['mean'] >= 0 else -0.05), 
                       f'{row["mean"]:.2f}\n(n={int(row["count"])})', 
                       ha='center', va='bottom' if row['mean'] >= 0 else 'top', 
                       fontsize=13, fontweight='bold')
    
    plt.suptitle('Sentiment Analysis by Demographic Groups', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

#%%
# 9.7 - Consumer Segmentation Preparation
print("\n Preparing for Consumer Segmentation...")

# Select features for clustering
cluster_features = ['q24_sentiment']

# Add encoded demographics
cluster_features.extend([col for col in encoded_demos if col in analysis_df.columns])

# Add composite scores if available
if composite_scores:
    cluster_features.extend(composite_scores[:2])

print("Features selected for clustering:")
for feature in cluster_features:
    print(f" - {feature}")

# Check if we have enough features
if len(cluster_features) >= 2:
    print(f" Ready for clustering with {len(cluster_features)} features")
    # Continued in the next section
else:
    print(" Need more features for meaningful clustering")


#%%
#!
# THIS IS THE INITIAL CLUSTER VALIDATION WHICH PRESENTED A WEAK STRUCTURE 
#THE OUTPUT IS SEEN IN APPENDIX C ON THE REPORT
#ONLY FOR THIS SECTION IT IS INCLUDED FOR TRANSPARENCY BUT NOT THE FINAL SEGMENT

#INITIAL SILHOUETTE ANALYSIS (COMMENTED FOR METHODOLOGICAL TRANSPARENCY):

#Initial silhouette analysis yielded a score of 0.373, indicating weak cluster structure 
#(Rousseeuw, 1987). This suggests Muslim women's preferences exist on a continuum rather 
#than forming distinct segments. The optimal number of clusters (5) included very small 
#segments (e.g., 3 respondents), indicating over-segmentation.

#This finding is methodologically significant as it:
#1. Challenges conventional market segmentation approaches
#2. Supports literature on Muslim women's diverse, non-homogeneous preferences  
#3. Justifies using fewer clusters for better interpretability

#Therefore, we proceed with 3 clusters based on both quantitative validity and 
#qualitative interpretability considerations.
#!
##%%
# 10.1 - CONSUMER SEGMENTATION (K-Means Clustering)

print(" CONSUMER SEGMENTATION ANALYSIS")
print("-"*10)

print("\n SELECTING FEATURES FOR SEGMENTATION:")
print("Based on mixed-methods approach combining:")

cluster_features = ['q24_sentiment']  
demographic_features = ['age_encoded', 'income_encoded', 'religious_encoded']
cluster_features.extend(demographic_features)

print("   - Quantitative: Sentiment scores + encoded demographics")
print("   - Qualitative: Will be integrated during segment interpretation")

print(f"\n Preparing data with {len(cluster_features)} features...")
cluster_data = analysis_df[cluster_features].dropna()
print(f"Sample size: {len(cluster_data)} respondents ({len(cluster_data)/len(analysis_df)*100:.1f}% of dataset)")

if len(cluster_data) < 30:
    print("  Warning: Small sample size may limit generalizability (acknowledged in methodology 3.6)")

scaler = StandardScaler()
cluster_data_scaled = scaler.fit_transform(cluster_data)

print("\n Applying silhouette analysis and elbow method to determine optimal clusters...")

from sklearn.metrics import silhouette_score

cluster_range = range(2, 8)
wcss = []
silhouette_scores = []

for n_clusters in cluster_range:
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(cluster_data_scaled)
    
    wcss.append(kmeans.inertia_)
    
    if n_clusters > 1:
        silhouette_avg = silhouette_score(cluster_data_scaled, cluster_labels)
        silhouette_scores.append(silhouette_avg)
        print(f"Clusters: {n_clusters} - Silhouette Score: {silhouette_avg:.3f}")

# Create  visualisations with labels
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

#  Elbow plot with labels
ax1.plot(cluster_range, wcss, marker='o', linestyle='--', linewidth=2, markersize=8)
ax1.set_xlabel('Number of Clusters', fontsize=12)
ax1.set_ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=12)
ax1.set_title('Elbow Method for Optimal Cluster Selection', fontsize=14, fontweight='bold')
ax1.set_xticks(cluster_range)
ax1.grid(True, alpha=0.3)

# Add value labels to elbow points
for i, txt in enumerate(wcss):
    ax1.annotate(f'{txt:.0f}', (cluster_range[i], wcss[i]), 
                textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)

#  Silhouette score plot with labels
ax2.plot(range(2, 8), silhouette_scores, marker='s', linestyle='--', color='orange', 
         linewidth=2, markersize=8)
ax2.set_xlabel('Number of Clusters', fontsize=12)
ax2.set_ylabel('Silhouette Score', fontsize=12)
ax2.set_title('Silhouette Analysis: Cluster Quality Assessment', fontsize=14, fontweight='bold')
ax2.set_xticks(range(2, 8))
ax2.grid(True, alpha=0.3)

# Add value labels to silhouette points
for i, txt in enumerate(silhouette_scores):
    ax2.annotate(f'{txt:.3f}', (i+2, silhouette_scores[i]), 
                textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)

plt.tight_layout()
plt.show()

optimal_clusters_silhouette = silhouette_scores.index(max(silhouette_scores)) + 2
optimal_clusters = optimal_clusters_silhouette

print(f"\n Quantitative cluster validation:")
print(f"  - Optimal clusters by silhouette score: {optimal_clusters_silhouette} (score: {max(silhouette_scores):.3f})")

print(f"\n Silhouette score interpretation:")
print(f"  - Score range: -1 to +1")
print(f"  - Scores > 0.5: Reasonable structure")
print(f"  - Scores > 0.7: Strong structure")
print(f"  - Current score ({max(silhouette_scores):.3f}): {'Strong structure' if max(silhouette_scores) > 0.7 else 'Reasonable structure' if max(silhouette_scores) > 0.5 else 'Weak structure'}")

# Apply final clustering and print detailed segment information
print(f"\n Applying K-Means with {optimal_clusters} clusters...")
final_kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)
final_cluster_labels = final_kmeans.fit_predict(cluster_data_scaled)

# Add cluster labels to the dataframe
cluster_data_with_labels = cluster_data.copy()
cluster_data_with_labels['cluster'] = final_cluster_labels

print(f"\n DETAILED SEGMENT ANALYSIS FOR {optimal_clusters} CLUSTERS:")
print("="*50)

for cluster_num in range(optimal_clusters):
    cluster_subset = cluster_data_with_labels[cluster_data_with_labels['cluster'] == cluster_num]
    cluster_size = len(cluster_subset)
    
    print(f"\n--- SEGMENT {cluster_num} ---")
    print(f"Size: {cluster_size} respondents ({cluster_size/len(cluster_data)*100:.1f}%)")
    print(f"Demographic Profile:")
    print(f"  - Average Age (encoded): {cluster_subset['age_encoded'].mean():.2f}")
    print(f"  - Average Income (encoded): {cluster_subset['income_encoded'].mean():.2f}")
    print(f"  - Average Religious Observance (encoded): {cluster_subset['religious_encoded'].mean():.2f}")
    print(f"Sentiment Profile:")
    print(f"  - Average Q24 Sentiment: {cluster_subset['q24_sentiment'].mean():.3f}")
    print(f"  - Sentiment Std Dev: {cluster_subset['q24_sentiment'].std():.3f}")
    
    # Print actual value ranges for key variables
    print(f"Key Variable Ranges:")
    print(f"  - Age range: {cluster_subset['age_encoded'].min():.1f} to {cluster_subset['age_encoded'].max():.1f}")
    print(f"  - Income range: {cluster_subset['income_encoded'].min():.1f} to {cluster_subset['income_encoded'].max():.1f}")
    print(f"  - Sentiment range: {cluster_subset['q24_sentiment'].min():.3f} to {cluster_subset['q24_sentiment'].max():.3f}")

# Print overall cluster statistics
print(f"\n OVERALL CLUSTER STATISTICS:")
print(f"Total respondents clustered: {len(cluster_data)}")
print(f"Cluster size distribution:")
cluster_sizes = cluster_data_with_labels['cluster'].value_counts().sort_index()
for cluster_num, size in cluster_sizes.items():
    print(f"  Segment {cluster_num}: {size} respondents ({size/len(cluster_data)*100:.1f}%)")

print(f"\nFinal silhouette score: {silhouette_score(cluster_data_scaled, final_cluster_labels):.3f}")

#%%

#THIS IS THE FINAL SEGMENT USED IN CHAPTER 4.5, THIS PROVIDED WHAT WAS
#INTERPRETED AS MORE REPRESENTATIVE CLUSTERS OF 3 IN CONSIDERATION TO THE SIZE AND SENTIMENTS SEEN IN THE PREVIOUS SENTIMENT

# 10.1 - CONSUMER SEGMENTATION (K-Means Clustering)
print(" CONSUMER SEGMENTATION ANALYSIS")
print("-"*10)

# 1. FEATURE SELECTION (As per methodology section 3.4)
print("\n SELECTING FEATURES FOR SEGMENTATION:")
print("Based on mixed-methods approach combining:")

# Quantitative features (demographics + sentiment)
cluster_features = ['q24_sentiment']  # From NLP analysis of Q24

# Add encoded demographics (as described in methodology)
demographic_features = ['age_encoded', 'income_encoded', 'religious_encoded']
cluster_features.extend(demographic_features)

print("   - Quantitative: Sentiment scores + encoded demographics")
print("   - Qualitative: Will be integrated during segment interpretation")

# 2. DATA PREPARATION
print(f"\n Preparing data with {len(cluster_features)} features...")
cluster_data = analysis_df[cluster_features].dropna()
print(f"Sample size: {len(cluster_data)} respondents ({len(cluster_data)/len(analysis_df)*100:.1f}% of dataset)")

if len(cluster_data) < 30:
    print("  Warning: Small sample size may limit generalizability (acknowledged in methodology 3.6)")

# Scale data (important for K-Means)
scaler = StandardScaler()
cluster_data_scaled = scaler.fit_transform(cluster_data)



# 3. DETERMINE OPTIMAL CLUSTERS (Revised approach)
print("\n Applying silhouette analysis with methodological refinement...")

from sklearn.metrics import silhouette_score

# Test fewer clusters for better interpretability
cluster_range = range(2, 6)  # Reduced from 2-8 to 2-5
wcss = []
silhouette_scores = []

for n_clusters in cluster_range:
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(cluster_data_scaled)
    
    wcss.append(kmeans.inertia_)
    silhouette_avg = silhouette_score(cluster_data_scaled, cluster_labels)
    silhouette_scores.append(silhouette_avg)
    print(f"Clusters: {n_clusters} - Silhouette Score: {silhouette_avg:.3f}")

# Create visualisation
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Elbow plot
ax1.plot(cluster_range, wcss, marker='o', linestyle='--')
ax1.set_xlabel('Number of Clusters')
ax1.set_ylabel('Within-Cluster Sum of Squares (WCSS)')
ax1.set_title('Elbow Method (Cluster=3)', fontsize=14, fontweight='bold')
ax1.set_xticks(cluster_range)
ax1.grid(True)

# Silhouette score plot
ax2.plot(cluster_range, silhouette_scores, marker='o', linestyle='--', color='orange')
ax2.set_xlabel('Number of Clusters')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Analysis (Silhouette Analysis= 0.326)', fontsize=14, fontweight='bold')
ax2.set_xticks(cluster_range)
ax2.grid(True)

plt.tight_layout()
plt.show()

# 4. SELECT OPTIMAL CLUSTERS (Methodologically informed selection)
print(f"\n METHODOLOGICALLY-INFORMED CLUSTER SELECTION:")

# Choose based on silhouette score but prioritse interpretability
best_score_idx = silhouette_scores.index(max(silhouette_scores))
optimal_by_score = cluster_range[best_score_idx]

# Override if score is still weak - choose simpler structure
if max(silhouette_scores) < 0.5:
    optimal_clusters = 3  # Force interpretability over weak optimization
    print(f"  - Best silhouette score: {optimal_by_score} clusters (score: {max(silhouette_scores):.3f})")
    print(f"  - Overriding to {optimal_clusters} clusters due to weak structure")
    print(f"  - Justification: Prefer interpretable segments over artificial optimization")
else:
    optimal_clusters = optimal_by_score
    print(f"  - Selected: {optimal_clusters} clusters (score: {max(silhouette_scores):.3f})")

print(f"\n FINAL METHODOLOGICAL RATIONALE:")
print(f"  - Initial analysis revealed weak cluster structure (0.373) with segments containing of 3, 9 etc.. These segments had an overlap of sentiment, whilst this segment is slightly smaller at 0.326, the analysis based on demographics and segments where seen as more distinct")
print(f"  - Muslim women's preferences form a continuum rather than distinct segments")  
print(f"  - Using {optimal_clusters} clusters balances statistical and interpretive validity")
print(f"  - Aligns with mixed-methods approach: quantitative guidance + qualitative sense-making")


# 5. APPLY K-MEANS CLUSTERING WITH OPTIMAL CLUSTERS
print(f"\n Applying K-Means clustering with {optimal_clusters} clusters...")
kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(cluster_data_scaled)

# Calculate final silhouette score
final_silhouette = silhouette_score(cluster_data_scaled, cluster_labels)
print(f" Final model silhouette score: {final_silhouette:.3f}")

# Add to analysis dataframe
analysis_df.loc[cluster_data.index, 'consumer_segment'] = cluster_labels
print(f" Successfully segmented consumers into {optimal_clusters} distinct groups")

# 6. VISUALISE CLUSTER QUALITY
# PCA for visualisation (if more than 2 features)
if len(cluster_features) > 2:
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    cluster_data_2d = pca.fit_transform(cluster_data_scaled)
    
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(cluster_data_2d[:, 0], cluster_data_2d[:, 1], 
                         c=cluster_labels, cmap='viridis', alpha=0.7)
    plt.colorbar(scatter)
    plt.title(f'Cluster visualisation (PCA-reduced)\nSilhouette Score: {final_silhouette:.3f}', 
              fontsize=14, fontweight='bold')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    plt.show()
    
    print(f" PCA explained variance: {pca.explained_variance_ratio_.sum():.1%}")


# 7. QUALITATIVE VALIDATION (As described in methodology 3.4)
print("\n QUALITATIVE VALIDATION PROCESS:")

# Save segment assignments for qualitative analysis
analysis_df.to_csv('data_with_segments.csv', index=False)
print(" Segment data saved for mixed-methods analysis")

# 8.  SEGMENT ANALYSIS RESULTS
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print(" COMPREHENSIVE SEGMENT ANALYSIS RESULTS")
print("-"*10)#Will print - 10 times

# Functions for interpretation
def get_age_description(encoded_value):
    """Convert encoded age value to descriptive category"""
    if pd.isna(encoded_value):
        return "Unknown"
    elif encoded_value < 1.5:
        return "Young (18-34)"
    elif encoded_value < 2.5:
        return "Middle-aged (35-44)"
    else:
        return "Mature (45+)"

def get_income_description(encoded_value):
    """Convert encoded income value to descriptive category"""
    if pd.isna(encoded_value):
        return "Unknown"
    elif encoded_value < 1.5:
        return "Low-Income (<£2k)"
    elif encoded_value < 2.5:
        return "Middle-Income (£2k-£3k)"
    elif encoded_value < 3.5:
        return "Upper-Middle (£3k-£4k)"
    else:
        return "High-Income (£4k+)"

def get_religious_description(encoded_value):
    """Convert encoded religious observance to descriptive category"""
    if pd.isna(encoded_value):
        return "Unknown"
    elif encoded_value < 1:
        return "Less-Religious"
    elif encoded_value < 2:
        return "Religious"
    else:
        return "Highly-Religious"

def get_sentiment_description(sentiment_score):
    """Convert sentiment score to descriptive category"""
    if pd.isna(sentiment_score):
        return "Unknown"
    elif sentiment_score > 0.3:
        return "Very Positive"
    elif sentiment_score > 0.1:
        return "Positive"
    elif sentiment_score > -0.1:
        return "Neutral"
    elif sentiment_score > -0.3:
        return "Negative"
    else:
        return "Very Negative"

# 8.1 Segment Sizes and Proportions
print("\n SEGMENT SIZE DISTRIBUTION:")
segment_counts = analysis_df['consumer_segment'].value_counts().sort_index()
total_respondents = segment_counts.sum()

for segment, count in segment_counts.items():
    percentage = (count / total_respondents) * 100
    print(f"Segment {segment}: {count} respondents ({percentage:.1f}%)")

# 8.2 Detailed Segment Characteristics
print("\n DETAILED SEGMENT CHARACTERISTICS:")

# Create a comprehensive profile for each segment
for segment in range(optimal_clusters):
    segment_data = analysis_df[analysis_df['consumer_segment'] == segment]
    segment_size = len(segment_data)
    
    print(f"\n{'-'*10}")
    print(f"SEGMENT {segment} PROFILE ({segment_size} respondents)")
    print(f"{'-'*10}")
    
    # Demographic profile
    print("\nDEMOGRAPHIC PROFILE:")
    if 'age_encoded' in segment_data.columns:
        age_mean = segment_data['age_encoded'].mean()
        age_desc = get_age_description(age_mean)
        print(f"  • Average Age: {age_desc} (encoded: {age_mean:.2f})")
    
    if 'income_encoded' in segment_data.columns:
        income_mean = segment_data['income_encoded'].mean()
        income_desc = get_income_description(income_mean)
        print(f"  • Average Income: {income_desc} (encoded: {income_mean:.2f})")
    
    if 'religious_encoded' in segment_data.columns:
        religious_mean = segment_data['religious_encoded'].mean()
        religious_desc = get_religious_description(religious_mean)
        print(f"  • Religious Observance: {religious_desc} (encoded: {religious_mean:.2f})")
    
    # Sentiment analysis
    print("\nSENTIMENT PROFILE:")
    sentiment_mean = segment_data['q24_sentiment'].mean()
    sentiment_std = segment_data['q24_sentiment'].std()
    sentiment_desc = get_sentiment_description(sentiment_mean)
    
    print(f"  • Average Sentiment: {sentiment_mean:.3f} ({sentiment_desc})")
    print(f"  • Sentiment Variability: {sentiment_std:.3f}")

# 8.3 Comparative Analysis
print("\n COMPARATIVE ANALYSIS ACROSS SEGMENTS:")
print("\nSENTIMENT COMPARISON:")
sentiment_comparison = analysis_df.groupby('consumer_segment')['q24_sentiment'].agg(['mean', 'std', 'count'])
print(sentiment_comparison.round(3))

# 8.4 Key Differences Between Segments
print("\n KEY DIFFERENCES BETWEEN SEGMENTS:")

# Find which features vary most between segments
feature_variability = {}
for feature in cluster_features:
    if feature in analysis_df.columns:
        segment_means = analysis_df.groupby('consumer_segment')[feature].mean()
        variability = segment_means.std()  # Higher std = more variation between segments
        feature_variability[feature] = variability

# Sort by most variable features
sorted_features = sorted(feature_variability.items(), key=lambda x: x[1], reverse=True)

print("Features with most variation between segments:")
for feature, variability in sorted_features[:5]:
    print(f"  • {feature}: {variability:.3f}")

# 9. SEGMENT NAMING SUGGESTIONS
print("\n SEGMENT NAMING SUGGESTIONS:")
print("Based on demographic and sentiment characteristics:")

for segment in range(optimal_clusters):
    segment_data = analysis_df[analysis_df['consumer_segment'] == segment]
    
    # Get average values
    age_avg = segment_data['age_encoded'].mean()
    income_avg = segment_data['income_encoded'].mean()
    religious_avg = segment_data['religious_encoded'].mean()
    sentiment_avg = segment_data['q24_sentiment'].mean()
    
    # Generate name components
    age_desc = get_age_description(age_avg).split(' ')[0]  # Just "Young", "Middle-aged", etc.
    income_desc = get_income_description(income_avg).split(' ')[0]  # Just "Low-Income", etc.
    religious_desc = get_religious_description(religious_avg)
    sentiment_desc = get_sentiment_description(sentiment_avg).split(' ')[0]  # Just "Positive", etc.
    
    print(f"\nSegment {segment}: {age_desc} {religious_desc} {income_desc} ({sentiment_desc})")

# ADDITIONAL SILHOUETTE VALIDATION FOR 3-CLUSTER SOLUTION
print(f"\n ADDITIONAL SILHOUETTE VALIDATION FOR {optimal_clusters}-CLUSTER SOLUTION:")

# Calculate detailed silhouette analysis
from sklearn.metrics import silhouette_samples

silhouette_vals = silhouette_samples(cluster_data_scaled, cluster_labels)
segment_silhouette_means = []

for segment in range(optimal_clusters):
    segment_silhouette = silhouette_vals[cluster_labels == segment]
    segment_mean = segment_silhouette.mean()
    segment_silhouette_means.append(segment_mean)
    print(f"Segment {segment}: Mean silhouette score = {segment_mean:.3f} (n={sum(cluster_labels == segment)})")

# Overall validation
print(f"\n 3-Cluster Solution Validation:")
print(f"• Overall silhouette score: {final_silhouette:.3f}")
print(f"• Segment silhouette range: {min(segment_silhouette_means):.3f} - {max(segment_silhouette_means):.3f}")
print(f"• Silhouette consistency: {'Good' if max(segment_silhouette_means) - min(segment_silhouette_means) < 0.2 else 'Variable'}")

# Interpret the results
print(f"\n Interpretation (Rousseeuw, 1987):")
if final_silhouette >= 0.5:
    print("• Reasonable cluster structure found")
elif final_silhouette >= 0.25:
    print("• Weak but potentially useful structure")
    print("• Preferences exist on a continuum rather than distinct segments")
else:
    print("• No substantial cluster structure detected")

print(f"• This supports the methodological choice for {optimal_clusters} interpretable clusters")

#%%
#Section 4 Representation
#%%
#In the following section inital errors occured with the environment code improperly calling the correct data for the the columns,
# this meant the this data was initially hard coded. Typically it should work only as a temporary fix, through the tolist function the correct file names where located.
#This same occurence had occured to questions Q35, Q38, Q39, Q40, and Q41.

# Seting a consistent style for all dashboards
plt.style.use('default')


 
# DASHBOARD 1: Q32, Q33, Q34
 
fig1, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
fig1.suptitle('Modest Swimwear Priorities and Representation', fontsize=16, fontweight='bold')

# Q32: Fashion vs Modesty Priorities (Pie Chart)
q32_col = "Do you feel current modest swimwear prioritises fashion trends or modesty values?"
q32_data = df_copy[q32_col].value_counts().values
q32_labels = df_copy[q32_col].value_counts().index
q32_colors = ['#FF6B6B', '#E6E6FA', '#6BCA8E', '#FFD700']

wedges, texts, autotexts = ax1.pie(q32_data, labels=q32_labels, autopct='%1.1f%%', 
                                   colors=q32_colors, startangle=90)
ax1.set_title('Q32: Fashion vs Modesty Priorities', fontsize=14, fontweight='bold')

# Q33: Excluded/Misrepresented (Word Cloud)
q33_col = 'Have you felt excluded or misrepresented by how modest swimwear is advertised?'
q33_responses = df_copy[q33_col].dropna()
if not q33_responses.empty:
    q33_text = ' '.join(q33_responses.astype(str))
    wordcloud = WordCloud(width=400, height=300, background_color='white', colormap='Reds').generate(q33_text)
    ax2.imshow(wordcloud, interpolation='bilinear')
else:
    ax2.text(0.5, 0.5, 'No responses available', ha='center', va='center', fontsize=12)
ax2.set_title('Q33: Feelings of Exclusion/Misrepresentation', fontsize=14, fontweight='bold')#Will set the name for the dashboard as seen in the brackets.
ax2.axis('off')

# Q34: Alienated/Misrepresented (Pie Chart)


# Q32: Fashion vs Modesty Priorities (Pie Chart)
q34_col = "Have you ever felt alienated or misrepresented by how modest swimwear is advertised or portrayed in the media?"
q34_data = df_copy[q34_col].value_counts().values
q34_labels = df_copy[q34_col].value_counts().index  # Use q34_col for labels
q34_colors = ['#FF6B6B', '#6BCA8E', '#E6E6FA']  # Three colors for three categories

wedges, texts, autotexts = ax3.pie(q34_data, labels=q34_labels, autopct='%1.1f%%', 
                                   colors=q34_colors, startangle=90)
ax3.set_title('Q34: Alienated/Misrepresented in Media', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('dashboard1_priorities_representation.png', dpi=300, bbox_inches='tight')
plt.show()

# SENTIMENT ANALYSIS FOR Q33
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers who may hve difficulties focusing on words see where the seperatation of the output from the title of output.*10 Makes the symbol print 10 times in a row.
print("SENTIMENT ANALYSIS: Q33 - Exclusion/Misrepresentation")
print("-"*10)#Will print - 10 times

if not q33_responses.empty:
    # analyse sentiment for each response
    sentiments = []
    for response in q33_responses:
        blob = TextBlob(str(response))
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Classify sentiment
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        sentiments.append({
            'response': response,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'sentiment': sentiment
        })
    
    # Create DataFrame
    sentiment_df = pd.DataFrame(sentiments)
    
    # Calculate statistics
    avg_polarity = sentiment_df['polarity'].mean()
    avg_subjectivity = sentiment_df['subjectivity'].mean()
    sentiment_counts = sentiment_df['sentiment'].value_counts()
    
    print(f"Total responses: {len(sentiment_df)}")
    print(f"Average polarity: {avg_polarity:.3f} (-1 to +1)")
    print(f"Average subjectivity: {avg_subjectivity:.3f} (0 to 1)")
    print("\nSentiment distribution:")
    for sentiment, count in sentiment_counts.items():
        percentage = (count / len(sentiment_df)) * 100
        print(f"  {sentiment}: {count} responses ({percentage:.1f}%)")
    
    # visualise sentiment distribution
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    sentiment_counts.plot(kind='bar', color=['red', 'gray', 'green'])
    plt.title('Sentiment Distribution')
    plt.ylabel('Number of Responses')
    plt.xticks(rotation=0)
    
    plt.subplot(1, 2, 2)
    plt.hist(sentiment_df['polarity'], bins=20, color='skyblue', edgecolor='black')
    plt.axvline(avg_polarity, color='red', linestyle='--', label=f'Mean: {avg_polarity:.2f}')
    plt.title('Polarity Distribution')
    plt.xlabel('Polarity (-1 to +1)')
    plt.ylabel('Frequency')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Show sample responses for each sentiment
    print("\nSample responses:")
    for sentiment in sentiment_df['sentiment'].unique():
        sample = sentiment_df[sentiment_df['sentiment'] == sentiment].head(2)
        print(f"\n{sentiment} responses:")
        for _, row in sample.iterrows():
            # Shorten long responses for display
            response_text = row['response']
            if len(response_text) > 100:
                response_text = response_text[:100] + "..."
            print(f"  - '{response_text}' (Polarity: {row['polarity']:.2f})")
else:
    print("No responses available for sentiment analysis.")

 # PRINT RESULTS: Q32, Q33, Q34
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print("RESULTS: REPRESENTATION AND MEDIA PORTRAYAL")
print("-"*10)#Will print - 10 times

# Q32 Results
print(f"\nQ32: FASHION VS MODESTY PRIORITIES (n={sum(q32_data)})")
print("-" * 10)#Will print - 10 times
for label, count in zip(q32_labels, q32_data):
    percentage = (count / sum(q32_data)) * 100
    print(f"{label}: {count} ({percentage:.1f}%)")

# Q34 Results  
print(f"\nQ34: ALIENATED/MISREPRESENTED IN MEDIA (n={sum(q34_data)})")
print("-"*10)#Will print - 10 times
for label, count in zip(q34_labels, q34_data):
    percentage = (count / sum(q34_data)) * 100
    print(f"{label}: {count} ({percentage:.1f}%)")

# Q33 Top Words
if not q33_responses.empty:
    print(f"\nQ33: TOP WORDS - EXCLUSION/MISREPRESENTATION (n={len(q33_responses)})")
    print("-"*10)#Will print - 10 times
    all_text = ' '.join(q33_responses.astype(str))
    words = re.findall(r'\b[a-z]{4,}\b', all_text.lower())
    word_freq = Counter(words)
    # Remove common words
    stopwords = {'that','with','this','have','from','they','when','what','were','because','their','there'}
    meaningful_words = {word: count for word, count in word_freq.items() if word not in stopwords}
    top_15 = dict(sorted(meaningful_words.items(), key=lambda x: x[1], reverse=True)[:15])
    
    for word, count in top_15.items():
        print(f"{word}: {count}")
#%%
#This section looks at the final questions from section 4 on the initial form.
#There were originally diifculties for the environment calling the dataframe so a temporary solution was to manually input the data as seen on the spreadsheet.
print(df_copy.columns.tolist())
#This chevk is to ensure the names for q35-41 accurately reflect the names in the dataset.
#%%
# DASHBOARD 2: Q35, Q36, Q37
 
fig2, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
fig2.suptitle('Inclusion and Lived Experience', fontsize=16, fontweight='bold')

# Define the column name for Q35
q35_col = "Do you feel included in conversations about what modest swimwear should look like or offer?"

# Check if the column exists in df_copy
if q35_col in df_copy.columns:
    # Get the value counts for the responses
    value_counts = df_copy[q35_col].value_counts()
    
    # Since the responses are categorical, we need to ensure the order matches the labels we want
    # The labels are 'Frequently', 'Sometimes', 'Rarely', 'Never'
    # We can reindex the value_counts to this order to ensure consistency
    q35_labels = ['Frequently', 'Sometimes', 'Rarely', 'Never']
    q35_data = value_counts.reindex(q35_labels, fill_value=0).values
    
    # Now, we have data and labels that match
    q35_colors = ['#6BCA8E', '#A2D9A0', '#FFB366', '#FF6B6B']
    
    # Create the pie chart
    wedges, texts, autotexts = ax1.pie(q35_data, labels=q35_labels, autopct='%1.1f%%', 
                                       colors=q35_colors, startangle=90)
    ax1.set_title('Q35: Inclusion in Conversations', fontsize=14, fontweight='bold')
else:
    print(f"Column '{q35_col}' not found in DataFrame.")

# Q36: How Brands Can Involve People (Word Cloud)
q36_col = 'How can brands or researchers involve people like you more in shaping modest swimwear?'
q36_responses = df_copy[q36_col].dropna()
if not q36_responses.empty:
    q36_text = ' '.join(q36_responses.astype(str))
    wordcloud = WordCloud(width=400, height=300, background_color='white', colormap='Blues').generate(q36_text)
    ax2.imshow(wordcloud, interpolation='bilinear')
else:
    ax2.text(0.5, 0.5, 'No responses available', ha='center', va='center', fontsize=12)
ax2.set_title('Q36: How Brands Can Involve People', fontsize=14, fontweight='bold')
ax2.axis('off')

# Q37: Speaking on Lived Experience (Word Cloud)
q37_col = 'Do you feel people try to speak on your lived experience as a Muslim woman? For example your modesty. If yes, how?'
q37_responses = df_copy[q37_col].dropna()
if not q37_responses.empty:
    q37_text = ' '.join(q37_responses.astype(str))
    wordcloud = WordCloud(width=400, height=300, background_color='white', colormap='Purples').generate(q37_text)
    ax3.imshow(wordcloud, interpolation='bilinear')
else:
    ax3.text(0.5, 0.5, 'No responses available', ha='center', va='center', fontsize=12)
ax3.set_title('Q37: Speaking on Lived Experience', fontsize=14, fontweight='bold')
ax3.axis('off')

plt.tight_layout()
plt.savefig('dashboard2_inclusion_experience.png', dpi=300, bbox_inches='tight')
plt.show()

# SENTIMENT ANALYSIS FOR Q36
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print("SENTIMENT ANALYSIS: Q36 - How Brands Can Involve People")
print("-"*10)#Will print - 10 times

if not q36_responses.empty:
    # analyse sentiment for each response
    sentiments = []
    for response in q36_responses:
        blob = TextBlob(str(response))
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Classify sentiment
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        sentiments.append({
            'response': response,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'sentiment': sentiment
        })
    
    # Create DataFrame
    sentiment_df = pd.DataFrame(sentiments)
    
    # Calculate statistics
    avg_polarity = sentiment_df['polarity'].mean()
    avg_subjectivity = sentiment_df['subjectivity'].mean()
    sentiment_counts = sentiment_df['sentiment'].value_counts()
    
    print(f"Total responses: {len(sentiment_df)}")
    print(f"Average polarity: {avg_polarity:.3f} (-1 to +1)")
    print(f"Average subjectivity: {avg_subjectivity:.3f} (0 to 1)")
    print("\nSentiment distribution:")
    for sentiment, count in sentiment_counts.items():
        percentage = (count / len(sentiment_df)) * 100
        print(f"  {sentiment}: {count} responses ({percentage:.1f}%)")
    
    # Show sample responses for each sentiment
    print("\nSample responses:")
    for sentiment in sentiment_df['sentiment'].unique():
        sample = sentiment_df[sentiment_df['sentiment'] == sentiment].head(2)
        print(f"\n{sentiment} responses:")
        for _, row in sample.iterrows():
            # Shorten long responses for display
            response_text = row['response']
            if len(response_text) > 100:
                response_text = response_text[:100] + "..."
            print(f"  - '{response_text}' (Polarity: {row['polarity']:.2f})")
else:
    print("No responses available for sentiment analysis.")

# SENTIMENT ANALYSIS FOR Q37
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print("SENTIMENT ANALYSIS: Q37 - Speaking on Lived Experience")
print("-"*10)#Will print - 10 times

if not q37_responses.empty:
    # analyse sentiment for each response
    sentiments = []
    for response in q37_responses:
        blob = TextBlob(str(response))
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Classify sentiment
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        sentiments.append({
            'response': response,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'sentiment': sentiment
        })
    
    # Create DataFrame
    sentiment_df = pd.DataFrame(sentiments)
    
    # Calculate statistics
    avg_polarity = sentiment_df['polarity'].mean()
    avg_subjectivity = sentiment_df['subjectivity'].mean()
    sentiment_counts = sentiment_df['sentiment'].value_counts()
    
    print(f"Total responses: {len(sentiment_df)}")
    print(f"Average polarity: {avg_polarity:.3f} (-1 to +1)")
    print(f"Average subjectivity: {avg_subjectivity:.3f} (0 to 1)")
    print("\nSentiment distribution:")
    for sentiment, count in sentiment_counts.items():
        percentage = (count / len(sentiment_df)) * 100
        print(f"  {sentiment}: {count} responses ({percentage:.1f}%)")
    
    # Show sample responses for each sentiment
    print("\nSample responses:")
    for sentiment in sentiment_df['sentiment'].unique():
        sample = sentiment_df[sentiment_df['sentiment'] == sentiment].head(2)
        print(f"\n{sentiment} responses:")
        for _, row in sample.iterrows():
            # Shorten long responses for display
            response_text = row['response']
            if len(response_text) > 100:
                response_text = response_text[:100] + "..."
            print(f"  - '{response_text}' (Polarity: {row['polarity']:.2f})")
else:
    print("No responses available for sentiment analysis.")
# PRINT RESULTS: Q35, Q36, Q37
print("\n" + "-"*10)
print("RESULTS: INCLUSION AND LIVED EXPERIENCE")
print("-"*10)#Will print - 10 times

# Q35 Results
print(f"\nQ35: INCLUSION IN CONVERSATIONS (n={sum(q35_data)})")
print("-"*10)#Will print - 10 times
for label, count in zip(q35_labels, q35_data):
    percentage = (count / sum(q35_data)) * 100
    print(f"{label}: {count} ({percentage:.1f}%)")

# Q36 Top Words
if not q36_responses.empty:
    print(f"\nQ36: TOP WORDS - HOW BRANDS CAN INVOLVE PEOPLE (n={len(q36_responses)})")
    print("-"*10)#Will print - 10 times
    all_text = ' '.join(q36_responses.astype(str))
    words = re.findall(r'\b[a-z]{4,}\b', all_text.lower())
    word_freq = Counter(words)
    # Remove common words
    stopwords = {'that','with','this','have','from','they','when','what','were','because','their','there','about'}
    meaningful_words = {word: count for word, count in word_freq.items() if word not in stopwords}
    top_15 = dict(sorted(meaningful_words.items(), key=lambda x: x[1], reverse=True)[:15])
    
    for word, count in top_15.items():
        print(f"{word}: {count}")

# Q37 Top Words
if not q37_responses.empty:
    print(f"\nQ37: TOP WORDS - SPEAKING ON LIVED EXPERIENCE (n={len(q37_responses)})")
    print("-"*10)#Will print - 10 times
    all_text = ' '.join(q37_responses.astype(str))
    words = re.findall(r'\b[a-z]{4,}\b', all_text.lower())
    word_freq = Counter(words)
    # Remove common words
    stopwords = {'that','with','this','have','from','they','when','what','were','because','their','there','about'}
    meaningful_words = {word: count for word, count in word_freq.items() if word not in stopwords}
    top_15 = dict(sorted(meaningful_words.items(), key=lambda x: x[1], reverse=True)[:15])
    
    for word, count in top_15.items():
        print(f"{word}: {count}")
        
# PRINT RESULTS: Q35, Q36, Q37
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output.*10 Makes the symbol print 10 times in a row.
print("RESULTS: INCLUSION AND LIVED EXPERIENCE")
print("-"*10)#Will print - 10 times

# Q35 Results
print(f"\nQ35: INCLUSION IN CONVERSATIONS (n={sum(q35_data)})")
print("-"*10)#Will print - 10 times
for label, count in zip(q35_labels, q35_data):
    percentage = (count / sum(q35_data)) * 100
    print(f"{label}: {count} ({percentage:.1f}%)")

# Q36 Top Words
if not q36_responses.empty:
    print(f"\nQ36: TOP WORDS - HOW BRANDS CAN INVOLVE PEOPLE (n={len(q36_responses)})")
    print("-"*10)#Will print - 10 times
    all_text = ' '.join(q36_responses.astype(str))
    words = re.findall(r'\b[a-z]{4,}\b', all_text.lower())
    word_freq = Counter(words)
    # Remove common words
    stopwords = {'that','with','this','have','from','they','when','what','were','because','their','there','about'}
    meaningful_words = {word: count for word, count in word_freq.items() if word not in stopwords}
    top_15 = dict(sorted(meaningful_words.items(), key=lambda x: x[1], reverse=True)[:15])
    
    for word, count in top_15.items():
        print(f"{word}: {count}")

# Q37 Top Words
if not q37_responses.empty:
    print(f"\nQ37: TOP WORDS - SPEAKING ON LIVED EXPERIENCE (n={len(q37_responses)})")
    print("-"*10)#Will print - 10 times
    all_text = ' '.join(q37_responses.astype(str))
    words = re.findall(r'\b[a-z]{4,}\b', all_text.lower())
    word_freq = Counter(words)
    # Remove common words
    stopwords = {'that','with','this','have','from','they','when','what','were','because','their','there','about'}
    meaningful_words = {word: count for word, count in word_freq.items() if word not in stopwords}
    top_15 = dict(sorted(meaningful_words.items(), key=lambda x: x[1], reverse=True)[:15])
    
    for word, count in top_15.items():
        print(f"{word}: {count}")
#%%
print(df_copy.columns.tolist())
#%%
# Initial debugging method to attempt to find the actual Q38 column, as the name was not being properly called.
#Python environment had crashed and failed there for attempts at hard coding the column names were used.
print("Searching for Q38 column...")
print("Available columns that might be Q38:")

# Show all columns that might be related to Q38
for i, col in enumerate(df_copy.columns):
    col_lower = col.lower()
    if any(term in col_lower for term in ['influence', 'decision', 'choose', 'swimwear', 'who', 'what']):
        print(f"  {i}: '{col}'")

# More specific search patterns
possible_q38_patterns = [
    'who or what influences',
    'influences your decision',
    'decision when choosing',
    'modest swimwear.*influence',
    'influence.*swimwear'
]

print("\nTrying specific patterns:")
for pattern in possible_q38_patterns:
    matching_cols = [col for col in df_copy.columns if re.search(pattern, col.lower())]
    if matching_cols:
        print(f"Pattern '{pattern}': {matching_cols}")
    else:
        print(f"Pattern '{pattern}': No matches")
#Debugging method to properly locate question 38 as initially it could noto be located
# Also check columns around the expected Q38 position 
print(f"\nColumns around expected Q38 position (indices 30-36):")
for i in range(37, 42):
    if i < len(df_copy.columns):
        print(f"  {i}: '{df_copy.columns[i]}'")

print("\nIf Q38 column isn't found, please check the column list above and specify the correct column name.")
#%%
# DASHBOARD 3: Q38
#The previous method did not work therefore we decided to find the correct column with its actual name
#Which in this section worked properly.

fig3, ax = plt.subplots(figsize=(12, 8))

# CORRECTED column name for Q38- the py file was unable to call 38 leading to incorrect visualisations 
q38_col = 'Who or what influences your decision when choosing modest swimwear? (Multiple Choice- Select all which apply)'

# Check if the column exists
if q38_col in df_copy.columns:
    print(f"Found Q38 column: '{q38_col}'")
    print(f"Number of non-null responses: {df_copy[q38_col].notna().sum()}")
    
    # Initialise a list to collect all choices
    all_choices = []
    
    # Iterate over each response in the column
    for response in df_copy[q38_col].dropna():
        # Split the response by SEMICOLONS to get individual choices
        choices = [choice.strip() for choice in response.split(';') if choice.strip()]
        all_choices.extend(choices)
    
    print(f"\nTotal individual choices found: {len(all_choices)}")
    
    # Count the frequency of each choice
    choice_counts = Counter(all_choices)
    print(f"Raw choice counts: {dict(choice_counts)}")
    
    # category mapping 
    category_mapping = {
        'I refer to Islamic sources (e.g. Qur\'an or hadith).': 'Islamic sources',
        'I refer to Islamic sources (e.g. Qur\'an or hadith)': 'Islamic sources',  # added variant
        'Islamic sources': 'Islamic sources',  # just in case
        'I make decisions independently': 'Personal judgement',
        'based on personal judgement.': 'Personal judgement',
        'personal judgement': 'Personal judgement',
        'I speak to family members.': 'Family members',
        'I follow what is available in shops or online.': 'Available options',
        'I speak to friends.': 'Friends',
        'I look at social media or influencers.': 'Social media',
        'I speak with my husband.': 'Husband',
        'I speak to an imam or qualified scholars.': 'Scholars',
        'No one influences my decision.': 'No one'
    }
    
    # Map the choices to categories
    mapped_choices = []
    unmatched_choices = set()
    
    for choice in all_choices:
        matched = False
        for pattern, category in category_mapping.items():
            if pattern in choice:
                mapped_choices.append(category)
                matched = True
                break
        if not matched:
            unmatched_choices.add(choice)
            # Default to the choice itself if no match found
            mapped_choices.append(choice)
    
    if unmatched_choices:
        print(f"Unmatched choices: {unmatched_choices}")
    
    # Count the mapped categories
    mapped_counts = Counter(mapped_choices)
    print(f"Mapped category counts: {dict(mapped_counts)}")
    
    # Define the expected labels in the desired order
    expected_labels = ['Islamic sources', 'Personal judgement', 'Family members', 'Available options', 
                       'Friends', 'Social media', 'Husband', 'Scholars', 'No one']
    
    # Create a list of counts corresponding to the expected labels
    q38_data = [mapped_counts.get(label, 0) for label in expected_labels]
    q38_labels = expected_labels
    
    print(f"Final q38_data: {q38_data}")
    print(f"Sum of q38_data: {sum(q38_data)}")
    
    # Only plot if we have data
    if sum(q38_data) > 0:
        # Now plot the bar chart
        colors = plt.cm.Set3(np.linspace(0, 1, len(q38_data)))
        y_pos = np.arange(len(q38_labels))
        bars = ax.barh(y_pos, q38_data, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(q38_labels)
        ax.set_xlabel('Number of Responses')
        ax.set_title('Q38: Decision Influences', fontsize=16, fontweight='bold')
        
        # Add value labels
        for i, v in enumerate(q38_data):
            ax.text(v + 0.5, i, str(v), va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('dashboard3_decision_influences.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # PRINT RESULTS: Q38
        print("\n" + "-"*10)
        print("RESULTS: DECISION INFLUENCES (Q38)")
        print("-"*10)
        print(f"\nQ38: WHO INFLUENCES MODEST SWIMWEAR DECISIONS? (n={sum(q38_data)})")
        print("-"*10)
        for label, count in zip(q38_labels, q38_data):
            percentage = (count / sum(q38_data)) * 100
            print(f"{label}: {count} ({percentage:.1f}%)")
    else:
        print("No data found for Q38. Cannot create plot.")
        ax.text(0.5, 0.5, 'No data available for Q38', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Q38: No Data Available', fontsize=16)
        plt.show()
        
else:
    print(f"Column '{q38_col}' not found in DataFrame.")
    ax.text(0.5, 0.5, 'Q38 column not found', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('Q38: Column Not Found', fontsize=16)
    plt.show()

print(f"\nQ38: WHO INFLUENCES MODEST SWIMWEAR DECISIONS? (n={sum(q38_data)})")
print("-"*10)#Will print - 10 times
for label, count in zip(q38_labels, q38_data):
    percentage = (count / sum(q38_data)) * 100
    print(f"{label}: {count} ({percentage:.1f}%)")

#Section 5 Emerging trends
# DASHBOARD 4: Q39, Q40

# Define column names
q39_col = "In your view, is modest clothing for Muslim women today shaped by any dominant cultural or aesthetic influences?"
q40_col = "Follow up from previous question: What do you think contributes to these dominant influences on modest clothing?"

# Create a 1x2 subplot for Q39 and Q40
fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig4.suptitle('Cultural Influences on Modest Fashion', fontsize=16, fontweight='bold')

# Process and plot Q39
if q39_col in df_copy.columns:
    # Get value counts and sort by count (descending)
    q39_counts = df_copy[q39_col].value_counts()
    
    # Create the bar chart
    colors1 = plt.cm.Paired(np.linspace(0, 1, len(q39_counts)))
    y_pos = np.arange(len(q39_counts))
    bars1 = ax1.barh(y_pos, q39_counts.values, color=colors1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(q39_counts.index)
    ax1.set_xlabel('Number of Responses')
    ax1.set_title('Q39: Cultural Influences', fontsize=14, fontweight='bold')
    
    # Add value labels
    for i, v in enumerate(q39_counts.values):
        ax1.text(v + 0.5, i, str(v), va='center', fontweight='bold')
        
    # PRINT RESULTS: Q39
    print("\nQ39 RESULTS:")
    print("-"*10)
    total_responses = q39_counts.sum()
    for response, count in q39_counts.items():
        percentage = (count / total_responses) * 100 if total_responses > 0 else 0
        print(f"{response}: {count} ({percentage:.1f}%)")
        
else:
    ax1.text(0.5, 0.5, 'Q39 data not available', ha='center', va='center', transform=ax1.transAxes)
    ax1.set_title('Q39: Data Not Available', fontsize=14)
    print("Q39: Column not found")

# Process and plot Q40
if q40_col in df_copy.columns:
    # Get value counts and sort by count (descending)
    q40_counts = df_copy[q40_col].value_counts()
    
   
    # categorise long "Other" responses to prevent overlapping
    def categorize_response(response):
        # Keep short responses as is
        if len(str(response)) <= 50:
            return response
        
        # Categorise long responses based on content
        response_lower = str(response).lower()
        if 'arab' in response_lower:
            return 'Cultural heritage/Arab influences'
        elif 'social media' in response_lower or 'influencer' in response_lower:
            return 'Social media/digital influences'
        elif 'western' in response_lower or 'european' in response_lower:
            return 'Western cultural influences'
        elif 'modest fashion industry' in response_lower or 'brand' in response_lower:
            return 'Fashion industry trends'
        else:
            return 'Other detailed response'
    
    # Apply categorisation
    categorized_responses = df_copy[q40_col].apply(categorize_response)
    q40_counts = categorized_responses.value_counts()
    
    
    # Create the bar chart
    colors2 = plt.cm.Set3(np.linspace(0, 1, len(q40_counts)))
    y_pos = np.arange(len(q40_counts))
    bars2 = ax2.barh(y_pos, q40_counts.values, color=colors2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(q40_counts.index)
    ax2.set_xlabel('Number of Responses')
    ax2.set_title('Q40: Contributing Factors', fontsize=14, fontweight='bold')
    
    # Add value labels
    for i, v in enumerate(q40_counts.values):
        ax2.text(v + 0.5, i, str(v), va='center', fontweight='bold')
        
    # PRINT RESULTS: Q40
    print("\nQ40 RESULTS:")
    print("-"*10)
    total_responses = q40_counts.sum()
    for response, count in q40_counts.items():
        percentage = (count / total_responses) * 100 if total_responses > 0 else 0
        print(f"{response}: {count} ({percentage:.1f}%)")
        
else:
    ax2.text(0.5, 0.5, 'Q40 data not available', ha='center', va='center', transform=ax2.transAxes)
    ax2.set_title('Q40: Data Not Available', fontsize=14)
    print("Q40: Column not found")

plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjusting for suptitle
plt.savefig('dashboard4_cultural_influences.png', dpi=300, bbox_inches='tight')
plt.show()

# PRINT RESULTS HEADER
print("\n" + "-"*10)
print("RESULTS: CULTURAL INFLUENCES (Q39-Q40)")
print("-"*10)


#%%
 
# DASHBOARD 5: Q41, Q42
 
fig5, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
fig5.suptitle('Cultural Incorporation and Recommendations', fontsize=16, fontweight='bold')

# Q41: Cultural Incorporation Interest (Pie Chart)
q41_data = [51, 31, 17]
q41_labels = ['Yes', 'Does not\nmatter', 'No']
q41_colors = ['#6BCA8E', '#E6E6FA', '#FF6B6B']

wedges, texts, autotexts = ax1.pie(q41_data, labels=q41_labels, autopct='%1.1f%%', 
                                   colors=q41_colors, startangle=90)
ax1.set_title('Q41: Interest in Cultural Incorporation', fontsize=14, fontweight='bold')

# Q42: Improvements/Recommendations (Word Cloud)
q42_col = 'Are there any improvements/ comments/ recommendations that you would like to offer about modest swimwear yet to be addressed?'
q42_responses = df_copy[q42_col].dropna()
if not q42_responses.empty:
    q42_text = ' '.join(q42_responses.astype(str))
    wordcloud = WordCloud(width=500, height=400, background_color='white', colormap='Greens').generate(q42_text)
    ax2.imshow(wordcloud, interpolation='bilinear')
else:
    ax2.text(0.5, 0.5, 'No responses available', ha='center', va='center', fontsize=12)
ax2.set_title('Q42: Improvements/Recommendations', fontsize=14, fontweight='bold')
ax2.axis('off')

plt.tight_layout()
plt.savefig('dashboard5_cultural_incorporation.png', dpi=300, bbox_inches='tight')
plt.show()

# SENTIMENT ANALYSIS FOR Q42
print("\n" + "-"*10)# Makes the printing console display a line above, this is being used for visibility to ensure readers can seperate the output from the title of output
print("SENTIMENT ANALYSIS: Q42 - Improvements/Recommendations")
print("-"*10)#Will print - 10 times

if not q42_responses.empty:
    # analyse sentiment for each response
    sentiments = []
    for response in q42_responses:
        blob = TextBlob(str(response))
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Classify sentiment
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        sentiments.append({
            'response': response,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'sentiment': sentiment
        })
    
    # Create DataFrame
    sentiment_df = pd.DataFrame(sentiments)
    
    # Calculate statistics
    avg_polarity = sentiment_df['polarity'].mean()
    avg_subjectivity = sentiment_df['subjectivity'].mean()
    sentiment_counts = sentiment_df['sentiment'].value_counts()
    
    print(f"Total responses: {len(sentiment_df)}")
    print(f"Average polarity: {avg_polarity:.3f} (-1 to +1)")
    print(f"Average subjectivity: {avg_subjectivity:.3f} (0 to 1)")
    print("\nSentiment distribution:")
    for sentiment, count in sentiment_counts.items():
        percentage = (count / len(sentiment_df)) * 100
        print(f"  {sentiment}: {count} responses ({percentage:.1f}%)")
    
    # visualise sentiment distribution
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    sentiment_counts.plot(kind='bar', color=['red', 'gray', 'green'])
    plt.title('Sentiment Distribution')
    plt.ylabel('Number of Responses')
    plt.xticks(rotation=0)
    
    plt.subplot(1, 2, 2)
    plt.hist(sentiment_df['polarity'], bins=20, color='skyblue', edgecolor='black')
    plt.axvline(avg_polarity, color='red', linestyle='--', label=f'Mean: {avg_polarity:.2f}')
    plt.title('Polarity Distribution')
    plt.xlabel('Polarity (-1 to +1)')
    plt.ylabel('Frequency')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Show sample responses for each sentiment
    print("\nSample responses:")
    for sentiment in sentiment_df['sentiment'].unique():
        sample = sentiment_df[sentiment_df['sentiment'] == sentiment].head(2)
        print(f"\n{sentiment} responses:")
        for _, row in sample.iterrows():
            # Shorten long responses for display
            response_text = row['response']
            if len(response_text) > 100:
                response_text = response_text[:100] + "..."
            print(f"  - '{response_text}' (Polarity: {row['polarity']:.2f})")
else:
    print("No responses available for sentiment analysis.")

# Sort by polarity
sorted_df = sentiment_df.sort_values(by='polarity')

print("\nResponses sorted by polarity:")
for _, row in sorted_df.iterrows():
    text = row['response'][:100] + "..." if len(row['response']) > 100 else row['response']
    print(f"Polarity: {row['polarity']:.2f} | Sentiment: {row['sentiment']} | Response: '{text}'")

print("\nSummary Table of Responses with Polarity Scores:")
print(sentiment_df[['polarity', 'sentiment']].describe())
#%% Data dictionaries
#For the 'data dictionaries section in the report we must list them all. 
#To ensure they are fully reported we will use call functions to efficiently list these.

import types  # Provides utility functions for working with Python type objects, commonly used for introspection and checking variable types programmatically.
import pprint  # Stands for "Pretty Print." Provides functionality to format and display complex data structures like dictionaries and lists.

print(" LISTING ALL DICTIONARIES IN THE GLOBAL SCOPE")
print("="*55)

# Get all variable names in the current global scope
all_vars = list(globals().keys())
# Create a PrettyPrinter for nice formatting
pp = pprint.PrettyPrinter(indent=4, width=100, depth=2, compact=False, sort_dicts=False)

dict_count = 0

for var_name in all_vars:
    # Get the variable's value
    var_value = globals()[var_name]
    
    # Check if it's a dictionary (and avoid showing the globals() dict itself)
    if isinstance(var_value, dict) and var_name != 'globals':
        dict_count += 1
        print(f"\n{dict_count}. {var_name}")
        print("-" * (len(str(var_name)) + 3)) # Underline the name
        try:
            pp.pprint(var_value)
        except Exception as e:
            print(f"    [Error printing {var_name}: {e}]")
        print() # Add a blank line between dicts

if dict_count == 0:
    print("No dictionaries found in the global scope.")
else:
    print(f"Total dictionaries found: {dict_count}")


# Create a CSV file to store all dictionary contents
with open('all_dictionaries_documentation.csv', 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    # Write the header row
    writer.writerow(['Dictionary_Name', 'Key', 'Value', 'Value_Type'])
    
    dict_count = 0
    
    for var_name in all_vars:
        # Get the variable's value
        var_value = globals()[var_name]
        
        # Check if it's a dictionary (and avoid showing the globals() dict itself)
        if isinstance(var_value, dict) and var_name != 'globals':
            dict_count += 1
            
            # Write each key-value pair from this dictionary to the CSV
            for key, value in var_value.items():
                # Handle different value types nicely
                if isinstance(value, dict):
                    value_str = str(value)  # Convert nested dict to string
                    value_type = 'nested_dict'
                else:
                    value_str = value
                    value_type = type(value).__name__
                
                writer.writerow([var_name, key, value_str, value_type])
            
            # Add an empty row between different dictionaries for readability
            writer.writerow([])  # Empty row as separator

    # Write a summary at the end
    writer.writerow([])
    writer.writerow(['SUMMARY', '', '', ''])
    writer.writerow(['Total dictionaries documented:', dict_count, '', ''])
    
print(f" All {dict_count} dictionaries have been saved to 'all_dictionaries_documentation.csv'")
#%%
#Tools inspiration
#https://strengejacke.github.io/sjPlot/reference/plot_likert.html used in section 6.3.