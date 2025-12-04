1. Problem & Dataset
    Goal:
    Predict laptop price (Final Price) using hardware specs. Compare OLS vs Ridge vs Lasso and understand how regularization affects coefficients and performance.
    Dataset (raw): 2160 rows, 12 columns from a Spanish e-commerce site.
    Columns:
    Laptop – name / identifier (string)
    Status – New / Refurbished
    Brand – laptop brand (27 categories)
    Model – model name (high-cardinality text)
    CPU – CPU description (text)
    GPU – GPU description (text, 60%+ missing)
    RAM – integer (GB)
    Storage – integer (GB)
    Storage type – SSD, eMMC, NaN
    Screen – float (inches)
    Touch – Yes / No
    Final Price – float (target, currency units)
    High-level pipeline we followed:
    Data understanding & basic checks
    Cleaning missing & inconsistent data
    Feature engineering (CPU, Brand, etc.)
    Encoding categorical variables
    Multicollinearity check via VIF and feature pruning
    Train–test split + scaling
    OLS baseline
    Ridge, Lasso, ElasticNet comparison
    Residual analysis and conclusions

2. Data Understanding
    2.1 Basic stats
    Key numeric columns:
    RAM: 4 → 128, right-skewed; most between 8–16 GB
    Storage: 0 → 4000, heavily right-skewed; most between 256–1000 GB
    Screen: 10.1 → 18, roughly normal around ~15.6
    Final Price: strongly right-skewed (many low/mid-price laptops, few very expensive ones)
    We did NOT transform X or y despite skew. Reason:
    Regression doesn’t require predictors to be normal.
    The relationship between features and price looked roughly monotonic and reasonable.
    Transforming y makes interpretation harder, and this project was about linear + regularization behavior more than squeezing every last bit of R².

    2.2 Missing values & duplicates
    Missing values:
    GPU: ~63% missing → unusable
    Storage type: ~2% missing
    Screen: 4 missing
    Storage: one row had Storage = 0 with Storage type = NaN
    Duplicates: none.

3. Cleaning & Imputation
    3.1 Fix the Storage = 0 row
    We found a single row with:
    Storage = 0
    Storage type = NaN
    Decision:
    Set Storage = 512 GB (typical mid-range value)
    Set Storage type = 'Unknown'
    Why:
    A real laptop with 0 GB storage is nonsense → data error.
    Only 1 row → not worth throwing away.
    Using 512 (mid-range) avoids biasing toward low or high end.

    3.2 Impute other missing values
    Storage type: fill NaN with "Unknown"
    Why: small % NaN; we don’t want to fabricate SSD vs HDD; better to mark it explicitly unknown.
    Screen: fill with median screen size
    Why: missing is tiny; screen is fairly symmetric; median is robust.
    GPU: dropped completely later (see below)
    After this, no missing values remained.

4. Column Decisions (Keep vs Drop)

    We evaluated each column:
    Dropped:
    Laptop
    Pure identifier, no predictive value.
    Model
    High cardinality text, no easy structured meaning, would create huge sparse dummies.
    GPU
    63% missing, parsing messy. For this project we chose not to rescue it.
    GPU clearly matters for price, but half-broken GPU is worse than no GPU in a regression drill project.
    Brand (raw)
    Replaced later with Brand_new (collapsed categories).
    CPU (raw)
    Replaced later with CPU_series_cleaned + CPU_brand → then further simplified to a single CPU tier feature.
    CPU_brand (later)
    Redundant with CPU series tier; would add multicollinearity without extra signal.
    Kept (core numeric/binary):
    Status (new vs refurbished)
    RAM
    Storage
    Storage type (temporary)
    Screen
    Touch
    Final Price (target)
    Kept, but cleaned/engineered:
    Brand → Brand_new
    CPU → CPU_series_cleaned

5. CPU Feature Engineering

    Raw CPU strings looked like:
    "Intel Core i5-1135G7"
    "Intel Celeron N4020"
    "AMD Ryzen 5 5500U"
    "Apple M1 Pro"
    "Qualcomm Snapdragon 8cx"
    Mediatek etc.
    Goal wasn’t to perfectly model CPU architecture.
    Goal was to create a compact, meaningful CPU tier feature that correlates with price.

    5.1 First extraction: CPU_series
    We:
    Took CPU_brand = first token (Intel, AMD, Apple, …)
    Parsed the series using pattern logic:
    Intel Core → i3, i5, i7, i9
    Intel low-end → Celeron, Pentium
    AMD Ryzen → Ryzen3/5/7/9 + cleaned weird suffixes
    Apple → M1, M2, M3
    Qualcomm → Snapdragon
    Mediatek → MT8183 (later mapped to Mediatek)
    Microsoft → SQ1
    We then normalized weird things like:
    RyzenAthlon, Ryzen3015e, Ryzen3020e, Ryzen3015Ce → mapped all to Ryzen3 (low-end Ryzen)
    MT8183 → Mediatek
    Final CPU_series_cleaned categories:
    ['i5', 'Celeron', 'i3', 'i7', 'Ryzen5', 'Ryzen7', 'Ryzen3', 'M1',
    'M2', 'Ryzen9', 'i9', 'Snapdragon', 'Pentium', 'M3', 'Mediatek', 'SQ1']

    Why this is good:
    Small number of interpretable classes (~16)
    Aligns with price tiers (i3 vs i5 vs i7, Ryzen 5 vs 7, M1/M2, etc.)
    Avoids explosion of categories like i5-1135G7, i5-1235U, etc., which are noise for regression.

6. Brand Collapsing

    Raw Brand had 27 categories:
    Major: Asus, HP, Lenovo, MSI, Acer, Apple, Dell, Microsoft, Gigabyte
    Rare: Razer, Medion, LG, Alurin, PcCom, Samsung, Vant, Deep Gaming, etc.
    We used value_counts and kept only the major brands (high frequency), grouped the rest as "Other".
    Final Brand_new categories:
    Asus, HP, Lenovo, MSI, Acer, Apple, Dell, Microsoft, Gigabyte, Other

    Why:
    Too many rare brands → lots of sparse dummy columns → unstable coefficients.
    Grouping low-frequency brands into Other stabilizes model and improves generalization.

7. Encoding Categorical Variables
    7.1 Binary encoding
    We converted:
    Status: New → 1, Refurbished → 0
    Touch: Yes → 1, No → 0
    Storage type: SSD → 1, else (eMMC, Unknown) → 0
    Later, Storage type was dropped due to high VIF.
    Why:
    Binary columns don’t need one-hot.
    Numeric 0/1 is directly usable in regression.

    7.2 One-Hot Encoding (OHE)
    We applied pd.get_dummies(..., drop_first=True) to:
    Brand_new
    CPU_series_cleaned
    Why drop_first=True:
    Avoids dummy variable trap (perfect multicollinearity).
    One category becomes the baseline; others show effect relative to it.
    Result: final design matrix with:
    Numeric/binary features: Status, RAM, Storage, Touch
    Dummies: all but one category of Brand and all but one of CPU_series_cleaned

8. Multicollinearity Check via VIF

    After encoding, we built X (features) and y (Final Price), then did:
    Train-test split (80/20)
    Scaling numeric columns (RAM, Storage) via MinMaxScaler on train only, then applied to test.
    Note: VIF was computed on X_train (scaled & numeric) after converting booleans to floats.

    8.1 Initial VIF results (key offenders)
    Storage type → VIF ≈ 31
    Screen → VIF ≈ 22
    Storage → VIF ≈ 10
    CPU_i7 → VIF ≈ 14
    Everything else had VIF < ~9.
    Interpretation:
    Storage type highly correlated with Storage (bigger SSDs on expensive laptops).
    Screen correlated with general premium configurations.
    Some CPU dummies correlated with other features (high-end CPUs in high-end configs), but we don’t want to drop those yet.

    8.2 Feature dropping using VIF + domain logic
    We do NOT blindly drop the highest VIF column.
    We combine:
    Business meaning (how important is this feature in real-world pricing?)
    Redundancy (is something else already capturing this signal?)
    VIF numbers.
    Step 1: Drop Storage type
    Redundant with Storage & price.
    Binary and crude; Storage is a richer signal.
    After dropping, VIF reduced slightly but Storage still ~10.
    Step 2: Drop Screen
    Screen size has weaker impact on price than CPU/RAM/Storage.
    High VIF (~22) and correlated with “premium build” in a fuzzy way.
    After dropping Screen, VIF for Storage fell below 10, and CPU_i7 also went down.
    Final VIFs:
    RAM ~6.8
    Storage ~10 (borderline but acceptable and important)
    CPU_i7 ~7.7
    Everything else < ~4
    Conclusion:
    We ended with a stable feature set with no insane multicollinearity and all remaining features having clear economic meaning.

9. Modeling Setup

    All modeling was done in a separate notebook using the exported cleaned dataset (df_final):
    Load cleaned file
    Define:
    X = all features except Final Price
    y = Final Price
    Train–test split: 80% train, 20% test, random_state=42
    Scaling:
    Fit MinMaxScaler on training numeric columns (RAM, Storage).
    Transform both X_train and X_test.
    Dummies and binary features were left as 0/1.

10. Baseline OLS Regression

    We used sklearn.linear_model.LinearRegression (OLS).
    Results:
    MAE ≈ 350.83
    MSE ≈ 281,057
    RMSE ≈ √MSE ≈ 530.19
    R² ≈ 0.695
    Interpretation:
    On average, predictions are off by ~350 currency units.
    Model explains about 69.5% of the variance in laptop prices.
    Remaining ~30% is unexplained due to:
    Missing major features (GPU, build, refresh rate, etc.)
    Noise and non-linearities.
    For this dataset and feature set, 0.69 R² is actually solid.

11. Regularization: Ridge, Lasso, Elastic Net

    11.1 Ridge Regression (α = 0.001)
    MAE ≈ 350.83
    MSE ≈ 281,059
    R² ≈ 0.6952 (almost identical)
    11.2 Lasso Regression (α = 0.001)
    MAE ≈ 350.83
    MSE ≈ 281,059
    R² ≈ 0.6952 (again identical)
    11.3 Elastic Net (α = 0.001, l1_ratio = 0.95)
    MAE ≈ 350.96
    MSE ≈ 281,299
    R² ≈ 0.6949 (slightly worse)
    Conclusion:
    Regularization (Ridge/Lasso/ElasticNet) did not improve performance.
    That’s because multicollinearity was already handled via VIF, and the model wasn’t overfitting badly.
    Regularization had almost nothing left to “fix”.

12. Coefficient Comparison (OLS vs Ridge vs Lasso)

    We built a table:
    All coefficients across OLS, Ridge, Lasso were nearly identical.
    Lasso didn’t shrink any coefficient to zero → no feature was clearly useless after preprocessing.
    Major positive coefficients (strong price drivers):
    Storage ~ +2500 per normalized unit
    RAM ~ +1800 per normalized unit
    CPU_series_cleaned_i9 ~ +145
    CPU_series_cleaned_Ryzen9 ~ high positive
    CPU_series_cleaned_M1, M2 ~ large positive
    Touch ~ +320
    Some brands (Microsoft, Dell, etc.) had positive price bumps.
    Small/negative coefficients:
    Pentium slightly negative (cheaper class)
    Ryzen3 almost baseline/weak
    Asus slightly negative vs baseline brand
    MSI slightly negative
    Interpretation:
    More RAM + more storage + high-end CPUs = higher price (intuitively correct).
    Touchscreen adds a significant premium.
    Apple/Microsoft and some brands are priced higher even after controlling for specs.

13. Residual Analysis

    We plotted:
    Histogram of residuals
    Roughly centered around 0.
    Approximately bell-shaped with some skew and long tails.
    Indicates model is fairly well-specified but has some extreme errors, especially for expensive laptops.
    Residuals vs Predicted values
    Dense cloud around 0 for mid-range prices.
    Residual spread increases with predicted price (fan shape).
    Some clear outliers (very high-priced laptops with large positive/negative errors).
    Interpretation:
    Linear model works reasonably well for mid-market laptops.
    For very cheap or very expensive laptops, errors are larger → missing features matter more there (GPU, premium display, etc.).
    Heteroscedasticity (variance increasing with price) is expected in such real-world pricing data.

14. Final Conclusions

    14.1 Modeling
    Best model: baseline OLS (LinearRegression)
    Performance: R² ≈ 0.695, MAE ≈ 351, RMSE ≈ 530
    Regularization (Ridge/Lasso/ElasticNet) did not offer meaningful gains because:
    We already removed the worst multicollinearity via VIF.
    Remaining features were not hugely redundant.
    Model wasn’t severely overfitting.

    14.2 Feature importance
    Most impactful predictors (after scaling):
    Storage (capacity)
    RAM
    High-end CPU tiers: i7, i9, Ryzen 7/9, Apple M1/M2
    Touchscreen
    Brand (especially Apple/Microsoft/Dell premium effect)
    Less impactful:
    Pentium, Ryzen3, some brand dummies.
    Dropped:
    GPU (too many missing)
    Screen (weak importance + multicollinearity)
    Storage type (redundant with Storage)
    Raw text columns (Laptop, Model, CPU, Brand, CPU_brand)

    14.3 Limitations

    No GPU → big missing piece for gaming/workstation pricing.
    No info about:
    Display resolution / refresh rate
    Year / generation
    Battery capacity
    Build quality (metal vs plastic)
    Linear model only — cannot capture complex non-linear interactions.