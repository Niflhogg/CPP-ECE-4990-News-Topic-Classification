import pandas as pd
import re

## Number of articles to use
SAMPLE_SIZE = 10000

# Load the dataset
df = pd.read_csv("data/faro_1942_filtered.csv")

# Randomly select articles
df = df.sample(
    n=min(SAMPLE_SIZE, len(df)),
    random_state=42
).reset_index(drop=True)

print(f"Selected {len(df)} articles for labeling.")
# Keywords for each topic
topic_keywords = {
    "crime": [
        "crime", "criminal", "murder", "homicide",
        "robbery", "robber", "burglary", "burglar",
        "theft", "thief", "stolen", "assault",
        "arson", "kidnapping", "kidnapper",
        "manslaughter", "larceny", "embezzlement",
        "bribery", "fraud", "forgery",
        "arrest", "arrested", "indicted", "indictment",
        "convicted", "conviction", "prosecutor",
        "sheriff", "detective", "gangster",
        "prison", "jail", "felony", "misdemeanor"
    ],

    "labor_movement": [
        "labor", "labour", "union", "unions",
        "labor movement", "organized labor",
        "labor organization", "labor union",
        "trade union", "workers union",
        "workers' union", "strike", "strikes",
        "striking", "striker", "strikers",
        "picket", "picketing", "pickets",
        "collective bargaining", "wage", "wages",
        "labor dispute", "work stoppage",
        "industrial workers", "factory workers",
        "american federation of labor",
        "congress of industrial organizations",
        "AFL", "CIO"
    ],

    "politics": [
        "political", "politics", "president",
        "presidential", "congress", "congressional",
        "senate", "senator", "senators",
        "house of representatives", "congressman",
        "congressmen", "governor", "governors",
        "mayor", "election", "elections",
        "electoral", "campaign", "campaigning",
        "ballot", "ballots", "voting", "vote",
        "democrat", "democratic", "republican",
        "republicans", "legislation", "legislature",
        "legislative", "federal government",
        "white house", "cabinet", "political party",
        "state department"
    ],

    "education": [
        "school", "schools", "high school",
        "elementary school", "public school",
        "private school", "university", "universities",
        "college", "colleges", "education",
        "educational", "teacher", "teachers",
        "teaching", "professor", "professors",
        "faculty", "student", "students",
        "pupil", "pupils", "classroom", "classrooms",
        "curriculum", "superintendent", "principal",
        "school board", "school district",
        "scholarship", "scholarships", "graduation",
        "graduate", "graduates", "examination",
        "examinations"
    ]
}

# Automatically assign labels
for topic, keywords in topic_keywords.items():

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(word) for word in keywords) + r")\b",
        flags=re.IGNORECASE
    )

    df[topic] = df["article"].fillna("").astype(str).str.contains(
        pattern,
        regex=True
    ).astype(int)

# Display label counts
print("\nAutomatic labeling results:")

for topic in topic_keywords:
    positive = int(df[topic].sum())
    negative = len(df) - positive

    print(f"\n{topic}:")
    print(f"Positive: {positive}")
    print(f"Negative: {negative}")
    print(f"Positive percentage: {positive / len(df) * 100:.2f}%")

# Save the labeled dataset
df.to_csv("data/faro_1942_auto_labeled_1000.csv", index=False)

print("\nSaved: data/faro_1942_auto_labeled_1000.csv")
