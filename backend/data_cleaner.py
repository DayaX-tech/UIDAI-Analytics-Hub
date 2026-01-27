import pandas as pd
import numpy as np
from pathlib import Path
from difflib import get_close_matches

class DataCleaner:
    """
    STRICT data cleaning - only accepts valid Indian states/UTs
    Rejects or corrects any invalid state names
    """
    
    # Official 28 States + 8 UTs (Total: 36)
    OFFICIAL_STATES_UTS = {
        # 28 States
        'andhra pradesh': 'Andhra Pradesh',
        'arunachal pradesh': 'Arunachal Pradesh',
        'assam': 'Assam',
        'bihar': 'Bihar',
        'chhattisgarh': 'Chhattisgarh',
        'goa': 'Goa',
        'gujarat': 'Gujarat',
        'haryana': 'Haryana',
        'himachal pradesh': 'Himachal Pradesh',
        'jharkhand': 'Jharkhand',
        'karnataka': 'Karnataka',
        'kerala': 'Kerala',
        'madhya pradesh': 'Madhya Pradesh',
        'maharashtra': 'Maharashtra',
        'manipur': 'Manipur',
        'meghalaya': 'Meghalaya',
        'mizoram': 'Mizoram',
        'nagaland': 'Nagaland',
        'odisha': 'Odisha',
        'punjab': 'Punjab',
        'rajasthan': 'Rajasthan',
        'sikkim': 'Sikkim',
        'tamil nadu': 'Tamil Nadu',
        'telangana': 'Telangana',
        'tripura': 'Tripura',
        'uttar pradesh': 'Uttar Pradesh',
        'uttarakhand': 'Uttarakhand',
        'west bengal': 'West Bengal',
        
        # 8 Union Territories
        'andaman and nicobar islands': 'Andaman and Nicobar Islands',
        'chandigarh': 'Chandigarh',
        'dadra and nagar haveli and daman and diu': 'Dadra and Nagar Haveli and Daman and Diu',
        'delhi': 'Delhi',
        'jammu and kashmir': 'Jammu and Kashmir',
        'ladakh': 'Ladakh',
        'lakshadweep': 'Lakshadweep',
        'puducherry': 'Puducherry',
    }
    
    # Comprehensive variations mapping
    STATE_CORRECTIONS = {
        # Andhra Pradesh
        'andrapradesh': 'Andhra Pradesh',
        'andhrapradesh': 'Andhra Pradesh',
        'ap': 'Andhra Pradesh',
        'a.p': 'Andhra Pradesh',
        'a.p.': 'Andhra Pradesh',
        
        # Arunachal Pradesh
        'arunanchal pradesh': 'Arunachal Pradesh',
        'arunanchal': 'Arunachal Pradesh',
        'arunachal': 'Arunachal Pradesh',
        
        # Chhattisgarh
        'chattisgarh': 'Chhattisgarh',
        'chhatisgarh': 'Chhattisgarh',
        'chattisghar': 'Chhattisgarh',
        'cg': 'Chhattisgarh',
        
        # Gujarat
        'gujrat': 'Gujarat',
        'gujraat': 'Gujarat',
        
        # Himachal Pradesh
        'himachal': 'Himachal Pradesh',
        'hp': 'Himachal Pradesh',
        'h.p': 'Himachal Pradesh',
        
        # Jammu and Kashmir
        'jammu & kashmir': 'Jammu and Kashmir',
        'jammu-kashmir': 'Jammu and Kashmir',
        'j&k': 'Jammu and Kashmir',
        'j & k': 'Jammu and Kashmir',
        'jk': 'Jammu and Kashmir',
        'j.k': 'Jammu and Kashmir',
        'kashmir': 'Jammu and Kashmir',
        'jammu': 'Jammu and Kashmir',
        
        # Karnataka
        'karnatak': 'Karnataka',
        'karnataaka': 'Karnataka',
        
        # Madhya Pradesh
        'madhyapradesh': 'Madhya Pradesh',
        'mp': 'Madhya Pradesh',
        'm.p': 'Madhya Pradesh',
        'm.p.': 'Madhya Pradesh',
        
        # Maharashtra
        'maharashtr': 'Maharashtra',
        'maharastra': 'Maharashtra',
        'maharashtra': 'Maharashtra',
        'mh': 'Maharashtra',
        'mumbai': 'Maharashtra',  # City to state
        'pune': 'Maharashtra',     # City to state
        
        # Odisha
        'orissa': 'Odisha',
        'orrisa': 'Odisha',
        'oddisha': 'Odisha',
        
        # Punjab
        'panjab': 'Punjab',
        'punjab': 'Punjab',
        
        # Rajasthan
        'rajsthan': 'Rajasthan',
        'rajastan': 'Rajasthan',
        
        # Tamil Nadu
        'tamilnadu': 'Tamil Nadu',
        'tamil-nadu': 'Tamil Nadu',
        'tn': 'Tamil Nadu',
        't.n': 'Tamil Nadu',
        'madras': 'Tamil Nadu',
        'chennai': 'Tamil Nadu',  # City to state
        
        # Uttar Pradesh
        'uttarpradesh': 'Uttar Pradesh',
        'uttar-pradesh': 'Uttar Pradesh',
        'up': 'Uttar Pradesh',
        'u.p': 'Uttar Pradesh',
        'u.p.': 'Uttar Pradesh',
        
        # Uttarakhand
        'uttaranchal': 'Uttarakhand',
        'uttrakhand': 'Uttarakhand',
        
        # West Bengal
        'westbengal': 'West Bengal',
        'west-bengal': 'West Bengal',
        'wb': 'West Bengal',
        'w.b': 'West Bengal',
        'bengal': 'West Bengal',
        'kolkata': 'West Bengal',  # City to state
        'calcutta': 'West Bengal',
        
        # Delhi
        'new delhi': 'Delhi',
        'newdelhi': 'Delhi',
        'nct of delhi': 'Delhi',
        'nct delhi': 'Delhi',
        'national capital territory of delhi': 'Delhi',
        
        # Puducherry
        'pondicherry': 'Puducherry',
        'pondy': 'Puducherry',
        
        # Dadra and Nagar Haveli
        'daman and diu': 'Dadra and Nagar Haveli and Daman and Diu',
        'dadra and nagar haveli': 'Dadra and Nagar Haveli and Daman and Diu',
        'dnh': 'Dadra and Nagar Haveli and Daman and Diu',
        'dadra & nagar haveli': 'Dadra and Nagar Haveli and Daman and Diu',
        'daman & diu': 'Dadra and Nagar Haveli and Daman and Diu',
        
        # Andaman and Nicobar
        'andaman & nicobar': 'Andaman and Nicobar Islands',
        'andaman and nicobar': 'Andaman and Nicobar Islands',
        'andaman-nicobar': 'Andaman and Nicobar Islands',
        'a&n islands': 'Andaman and Nicobar Islands',
        'a & n islands': 'Andaman and Nicobar Islands',
    }
    
    @staticmethod
    def standardize_state_name(state_name):
        """
        STRICT standardization - only returns valid state/UT names
        Returns None for unrecognized states
        """
        if pd.isna(state_name) or state_name is None:
            return None
            
        # Convert to lowercase and strip
        state_clean = str(state_name).lower().strip()
        
        # Remove extra spaces and special characters
        state_clean = ' '.join(state_clean.split())
        state_clean = state_clean.replace('_', ' ').replace('-', ' ')
        state_clean = ' '.join(state_clean.split())  # Again after replacement
        
        # Direct match in official list
        if state_clean in DataCleaner.OFFICIAL_STATES_UTS:
            return DataCleaner.OFFICIAL_STATES_UTS[state_clean]
        
        # Check corrections/variations
        if state_clean in DataCleaner.STATE_CORRECTIONS:
            return DataCleaner.STATE_CORRECTIONS[state_clean]
        
        # Try fuzzy matching as last resort
        official_names_lower = list(DataCleaner.OFFICIAL_STATES_UTS.keys())
        matches = get_close_matches(state_clean, official_names_lower, n=1, cutoff=0.85)
        
        if matches:
            return DataCleaner.OFFICIAL_STATES_UTS[matches[0]]
        
        # If no match found, return None (will be filtered out)
        print(f"⚠️  Unrecognized state name: '{state_name}' - REMOVED")
        return None
    
    @staticmethod
    def clean_dataframe(df, df_type='enrollment'):
        """
        Clean dataframe with STRICT state validation
        """
        if df is None or len(df) == 0:
            return df, {"status": "empty"}
        
        original_count = len(df)
        original_states = df['state'].nunique() if 'state' in df.columns else 0
        
        df_cleaned = df.copy()
        
        # Standardize state names (will set invalid ones to None)
        if 'state' in df_cleaned.columns:
            df_cleaned['state'] = df_cleaned['state'].apply(DataCleaner.standardize_state_name)
            
            # Remove rows with None/invalid states
            invalid_count = df_cleaned['state'].isna().sum()
            df_cleaned = df_cleaned[df_cleaned['state'].notna()]
            
            if invalid_count > 0:
                print(f"   ❌ Removed {invalid_count} records with invalid state names")
        
        # Standardize district names
        if 'district' in df_cleaned.columns:
            df_cleaned['district'] = df_cleaned['district'].str.strip().str.title()
        
        # Convert date
        if 'date' in df_cleaned.columns:
            try:
                df_cleaned['date'] = pd.to_datetime(df_cleaned['date'], format='%d-%m-%Y', errors='coerce')
                df_cleaned = df_cleaned[df_cleaned['date'].notna()]
            except:
                pass
        
        # Numeric columns
        numeric_cols = [col for col in df_cleaned.columns if col not in ['date', 'state', 'district', 'pincode']]
        for col in numeric_cols:
            df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce').fillna(0).astype(int)
        
        # Remove duplicates
        key_cols = [col for col in ['date', 'state', 'district', 'pincode'] if col in df_cleaned.columns]
        if key_cols:
            before_dedup = len(df_cleaned)
            df_cleaned = df_cleaned.drop_duplicates(subset=key_cols, keep='first')
            dedup_removed = before_dedup - len(df_cleaned)
            if dedup_removed > 0:
                print(f"   ❌ Removed {dedup_removed} duplicate records")
        
        quality_report = {
            "original_records": original_count,
            "cleaned_records": len(df_cleaned),
            "records_removed": original_count - len(df_cleaned),
            "original_states": original_states,
            "cleaned_states": df_cleaned['state'].nunique() if 'state' in df_cleaned.columns else 0,
            "data_quality_score": round((len(df_cleaned) / original_count * 100), 2) if original_count > 0 else 0
        }
        
        return df_cleaned, quality_report
    
    @staticmethod
    def get_data_quality_summary(biometric_df, demographic_df, enrollment_df):
        """
        Generate comprehensive data quality summary
        """
        print("=" * 60)
        print("🧹 CLEANING BIOMETRIC DATA")
        print("=" * 60)
        bio_cleaned, bio_report = DataCleaner.clean_dataframe(biometric_df, 'biometric')
        
        print("\n" + "=" * 60)
        print("🧹 CLEANING DEMOGRAPHIC DATA")
        print("=" * 60)
        demo_cleaned, demo_report = DataCleaner.clean_dataframe(demographic_df, 'demographic')
        
        print("\n" + "=" * 60)
        print("🧹 CLEANING ENROLLMENT DATA")
        print("=" * 60)
        enroll_cleaned, enroll_report = DataCleaner.clean_dataframe(enrollment_df, 'enrollment')
        
        # Get unique states across all datasets
        all_states = set(
            bio_cleaned['state'].unique().tolist() + 
            demo_cleaned['state'].unique().tolist() + 
            enroll_cleaned['state'].unique().tolist()
        )
        
        summary = {
            "biometric": bio_report,
            "demographic": demo_report,
            "enrollment": enroll_report,
            "overall": {
                "total_original_records": (
                    bio_report['original_records'] + 
                    demo_report['original_records'] + 
                    enroll_report['original_records']
                ),
                "total_cleaned_records": (
                    bio_report['cleaned_records'] + 
                    demo_report['cleaned_records'] + 
                    enroll_report['cleaned_records']
                ),
                "total_records_removed": (
                    bio_report['records_removed'] + 
                    demo_report['records_removed'] + 
                    enroll_report['records_removed']
                ),
                "unique_states": len(all_states),
                "states_list": sorted(list(all_states)),
                "official_states_count": 36,  # 28 states + 8 UTs
                "overall_quality_score": round(
                    ((bio_report['cleaned_records'] + demo_report['cleaned_records'] + enroll_report['cleaned_records']) / 
                     (bio_report['original_records'] + demo_report['original_records'] + enroll_report['original_records']) * 100), 2
                )
            }
        }
        
        print("\n" + "=" * 60)
        print("✅ CLEANING SUMMARY")
        print("=" * 60)
        print(f"Unique States Found: {len(all_states)}")
        print(f"States List: {', '.join(sorted(list(all_states)))}")
        print(f"Overall Quality Score: {summary['overall']['overall_quality_score']}%")
        print("=" * 60 + "\n")
        
        return bio_cleaned, demo_cleaned, enroll_cleaned, summary

def get_state_list():
    """Return list of all official state names"""
    return sorted(list(DataCleaner.OFFICIAL_STATES_UTS.values()))

def validate_state_name(state_name):
    """Check if state name is valid"""
    standardized = DataCleaner.standardize_state_name(state_name)
    return standardized in DataCleaner.OFFICIAL_STATES_UTS.values()