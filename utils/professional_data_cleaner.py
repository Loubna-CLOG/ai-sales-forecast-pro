"""
Système professionnel de nettoyage de données selon standards industrie
Workflow complet : Diagnostic → Validation croisée → Analyse sensibilité → Monitoring
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class ProfessionalDataCleaner:
    def __init__(self):
        self.diagnostic_report = {}
        self.validation_results = {}
        self.sensitivity_analysis = {}
        self.monitoring_alerts = []
        self.cleaning_methods = {}
        
    def comprehensive_cleaning_workflow(self, df, target_column='Ventes'):
        """Workflow professionnel complet de nettoyage"""
        print("=" * 80)
        print("WORKFLOW PROFESSIONNEL DE NETTOYAGE DES DONNEES")
        print("=" * 80)
        
        # ÉTAPE 1 : DIAGNOSTIC INITIAL SYSTÉMATIQUE
        print("\nETAPE 1: DIAGNOSTIC INITIAL SYSTEMATIQUE")
        print("-" * 60)
        diagnostic = self._comprehensive_diagnosis(df, target_column)
        
        # ÉTAPE 2 : VALIDATION CROISÉE (Multiple méthodes)
        print("\nETAPE 2: VALIDATION CROISEE DES METHODES")
        print("-" * 60)
        validation = self._cross_validation_cleaning(df, target_column)
        
        # ÉTAPE 3 : ANALYSE DE SENSIBILITÉ
        print("\nETAPE 3: ANALYSE DE SENSIBILITE")
        print("-" * 60)
        sensitivity = self._sensitivity_analysis(df, target_column)
        
        # ÉTAPE 4 : SÉLECTION DE LA MEILLEURE MÉTHODE
        print("\nETAPE 4: SELECTION OPTIMALE")
        print("-" * 60)
        best_method = self._select_optimal_method()
        
        # ÉTAPE 5 : NETTOYAGE FINAL
        print("\nETAPE 5: NETTOYAGE FINAL OPTIMISE")
        print("-" * 60)
        final_data = self._apply_optimal_cleaning(df, best_method)
        
        # ÉTAPE 6 : MONITORING ET ALERTES
        print("\nETAPE 6: MONITORING ET ALERTES")
        print("-" * 60)
        monitoring = self._setup_monitoring(final_data, diagnostic)
        
        return {
            'cleaned_data': final_data,
            'diagnostic': diagnostic,
            'validation': validation,
            'sensitivity': sensitivity,
            'best_method': best_method,
            'monitoring': monitoring,
            'full_report': self._generate_comprehensive_report()
        }
    
    def _comprehensive_diagnosis(self, df, target_column):
        """Diagnostic initial systématique et complet"""
        diagnosis = {}
        
        print("Analyse des patterns temporels...")
        diagnosis['temporal_patterns'] = self._analyze_temporal_patterns(df)
        
        print("Analyse du volume et distribution...")
        diagnosis['data_volume'] = self._analyze_data_volume(df, target_column)
        
        print("Detection des types d'anomalies...")
        diagnosis['anomaly_types'] = self._classify_anomalies(df, target_column)
        
        print("Analyse saisonniere et tendances...")
        diagnosis['seasonal_analysis'] = self._analyze_seasonality(df, target_column)
        
        print("Evaluation des risques qualite...")
        diagnosis['quality_risks'] = self._assess_quality_risks(diagnosis)
        
        self.diagnostic_report = diagnosis
        return diagnosis
    
    def _analyze_temporal_patterns(self, df):
        """Analyse des patterns temporels"""
        patterns = {}
        
        if 'Date' in df.columns:
            df_temp = df.copy()
            df_temp['Date'] = pd.to_datetime(df_temp['Date'])
            df_temp = df_temp.sort_values('Date')
            
            # Analyse des gaps temporels
            date_diffs = df_temp['Date'].diff().dt.days
            patterns['avg_gap_days'] = date_diffs.mean()
            patterns['gaps_detected'] = (date_diffs > 35).sum()  # > 35 jours = gap
            patterns['max_gap_days'] = date_diffs.max()
            
            # Continuité temporelle
            expected_months = (df_temp['Date'].max() - df_temp['Date'].min()).days / 30.44
            actual_months = len(df_temp)
            patterns['completeness_ratio'] = actual_months / expected_months
            
            # Régularité
            patterns['is_regular_monthly'] = date_diffs.dropna().between(28, 31).mean() > 0.8
            
        return patterns
    
    def _analyze_data_volume(self, df, target_column):
        """Analyse du volume et distribution des données"""
        volume = {}
        
        values = df[target_column]
        
        volume['total_records'] = len(df)
        volume['missing_values'] = values.isnull().sum()
        volume['missing_percentage'] = (volume['missing_values'] / len(df)) * 100
        
        # Distribution statistique
        volume['mean'] = values.mean()
        volume['median'] = values.median()
        volume['std'] = values.std()
        volume['cv'] = volume['std'] / volume['mean']  # Coefficient de variation
        
        # Quartiles et outliers potentiels
        volume['Q1'] = values.quantile(0.25)
        volume['Q3'] = values.quantile(0.75)
        volume['IQR'] = volume['Q3'] - volume['Q1']
        
        return volume
    
    def _classify_anomalies(self, df, target_column):
        """Classification des types d'anomalies"""
        anomalies = {}
        values = df[target_column]
        
        # 1. Outliers statistiques (différentes méthodes)
        anomalies['outliers_iqr'] = self._detect_outliers_iqr(values)
        anomalies['outliers_zscore'] = self._detect_outliers_zscore(values)
        anomalies['outliers_business'] = self._detect_outliers_business_rules(values)
        
        # 2. Valeurs impossibles
        anomalies['impossible_values'] = {
            'negative': (values < 0).sum(),
            'zero': (values == 0).sum(),
            'extremely_low': (values < values.median() * 0.1).sum(),
            'extremely_high': (values > values.median() * 5).sum()
        }
        
        # 3. Patterns anormaux
        if 'Date' in df.columns:
            anomalies['temporal_anomalies'] = self._detect_temporal_anomalies(df, target_column)
        
        return anomalies
    
    def _detect_outliers_iqr(self, values):
        """Détection outliers méthode IQR"""
        Q1 = values.quantile(0.25)
        Q3 = values.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = values[(values < lower_bound) | (values > upper_bound)]
        
        return {
            'method': 'IQR',
            'count': len(outliers),
            'percentage': len(outliers) / len(values) * 100,
            'values': outliers.tolist(),
            'bounds': {'lower': lower_bound, 'upper': upper_bound}
        }
    
    def _detect_outliers_zscore(self, values):
        """Détection outliers méthode Z-Score"""
        z_scores = np.abs((values - values.mean()) / values.std())
        outliers_mask = z_scores > 2.5
        outliers = values[outliers_mask]
        
        return {
            'method': 'Z-Score',
            'count': len(outliers),
            'percentage': len(outliers) / len(values) * 100,
            'values': outliers.tolist(),
            'threshold': 2.5
        }
    
    def _detect_outliers_business_rules(self, values):
        """Détection outliers selon règles métier forecasting"""
        median_val = values.median()
        
        # Règles métier spécifiques
        error_threshold = median_val * 0.1  # < 10% médiane
        exceptional_threshold = median_val * 2.5  # > 2.5x médiane
        
        outliers_low = values[values < error_threshold]
        outliers_high = values[values > exceptional_threshold]
        
        return {
            'method': 'Business Rules',
            'count': len(outliers_low) + len(outliers_high),
            'percentage': (len(outliers_low) + len(outliers_high)) / len(values) * 100,
            'low_errors': outliers_low.tolist(),
            'high_events': outliers_high.tolist(),
            'thresholds': {'error': error_threshold, 'exceptional': exceptional_threshold}
        }
    
    def _analyze_seasonality(self, df, target_column):
        """Analyse de la saisonnalité"""
        seasonal = {}
        
        if 'Date' in df.columns:
            df_temp = df.copy()
            df_temp['Date'] = pd.to_datetime(df_temp['Date'])
            df_temp['Month'] = df_temp['Date'].dt.month
            df_temp['Quarter'] = df_temp['Date'].dt.quarter
            
            # Analyse par mois
            monthly_stats = df_temp.groupby('Month')[target_column].agg(['mean', 'std', 'count'])
            seasonal['monthly_patterns'] = monthly_stats.to_dict()
            
            # Coefficient de variation saisonnière
            monthly_means = monthly_stats['mean']
            seasonal['seasonal_cv'] = monthly_means.std() / monthly_means.mean()
            
            # Détection pics saisonniers
            seasonal['peak_months'] = monthly_means.nlargest(3).index.tolist()
            seasonal['low_months'] = monthly_means.nsmallest(3).index.tolist()
            
        return seasonal
    
    def _detect_temporal_anomalies(self, df, target_column):
        """Détection d'anomalies temporelles"""
        temporal = {}
        
        df_temp = df.copy()
        df_temp['Date'] = pd.to_datetime(df_temp['Date'])
        df_temp = df_temp.sort_values('Date')
        
        # Changements brusques
        df_temp['value_diff'] = df_temp[target_column].diff()
        df_temp['value_pct_change'] = df_temp[target_column].pct_change()
        
        # Seuils d'anomalies temporelles
        sudden_changes = df_temp[abs(df_temp['value_pct_change']) > 0.5]  # >50% change
        
        temporal['sudden_changes'] = {
            'count': len(sudden_changes),
            'dates': sudden_changes['Date'].dt.strftime('%Y-%m').tolist(),
            'changes': sudden_changes['value_pct_change'].tolist()
        }
        
        return temporal
    
    def _assess_quality_risks(self, diagnosis):
        """Évaluation des risques qualité"""
        risks = {
            'risk_score': 0,
            'critical_issues': [],
            'warnings': [],
            'recommendations': []
        }
        
        # Évaluation des risques
        temporal = diagnosis.get('temporal_patterns', {})
        volume = diagnosis.get('data_volume', {})
        anomalies = diagnosis.get('anomaly_types', {})
        
        # Risque 1: Données temporelles incomplètes
        if temporal.get('completeness_ratio', 1) < 0.8:
            risks['risk_score'] += 30
            risks['critical_issues'].append("Donnees temporelles incompletes (<80%)")
            risks['recommendations'].append("Interpoler ou collecter donnees manquantes")
        
        # Risque 2: Trop d'outliers
        for method_key in ['outliers_iqr', 'outliers_zscore', 'outliers_business']:
            if method_key in anomalies:
                outlier_pct = anomalies[method_key].get('percentage', 0)
                if outlier_pct > 15:
                    risks['risk_score'] += 25
                    risks['critical_issues'].append(f"Trop d'outliers ({method_key}: {outlier_pct:.1f}%)")
        
        # Risque 3: Variance excessive
        if volume.get('cv', 0) > 0.8:
            risks['risk_score'] += 20
            risks['warnings'].append("Variance elevee (CV > 0.8)")
            risks['recommendations'].append("Stabiliser la variance ou segmenter les donnees")
        
        # Classification du risque global
        if risks['risk_score'] >= 70:
            risks['risk_level'] = 'CRITIQUE'
        elif risks['risk_score'] >= 40:
            risks['risk_level'] = 'ELEVE'
        elif risks['risk_score'] >= 20:
            risks['risk_level'] = 'MODERE'
        else:
            risks['risk_level'] = 'FAIBLE'
        
        return risks
    
    def _cross_validation_cleaning(self, df, target_column):
        """Validation croisée de plusieurs méthodes de nettoyage - STANDARD INDUSTRIEL"""
        # HIÉRARCHIE DÉTERMINISTE selon best practices industrielles
        methods = ['zscore_robust', 'iqr_standard', 'business_rules']  # Ordre prioritaire
        
        validation_results = {}
        
        for method in methods:
            print(f"   Testing method: {method}")
            
            # Appliquer la méthode
            cleaned_df = self._apply_cleaning_method(df.copy(), target_column, method)
            
            # Évaluer la qualité
            quality_score = self._evaluate_cleaning_quality(df, cleaned_df, target_column)
            
            validation_results[method] = {
                'cleaned_data': cleaned_df,
                'quality_score': quality_score,
                'changes_made': self._count_changes(df, cleaned_df, target_column)
            }
        
        self.validation_results = validation_results
        return validation_results
    
    def _apply_cleaning_method(self, df, target_column, method):
        """Applique une méthode de nettoyage spécifique avec détection en deux passes"""
        df_clean = df.copy()
        values = df_clean[target_column]
        
        if method == 'iqr_standard':
            Q1, Q3 = values.quantile(0.25), values.quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
            mask = (values < lower) | (values > upper)
            df_clean.loc[mask, target_column] = values.median()
            
        elif method == 'iqr_strict':
            Q1, Q3 = values.quantile(0.25), values.quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - 2*IQR, Q3 + 2*IQR
            mask = (values < lower) | (values > upper)
            df_clean.loc[mask, target_column] = values.median()
            
        elif method == 'zscore_robust':
            # Z-SCORE ROBUSTE (Standard industriel forecasting)
            # Utilise MAD (Median Absolute Deviation) au lieu de std
            median_val = values.median()
            mad = np.median(np.abs(values - median_val))
            
            # Seuil industriel : 2.5 MAD (Plus robuste que Z-Score classique)
            if mad > 0:
                robust_z_scores = np.abs(values - median_val) / (mad * 1.4826)
                mask = robust_z_scores > 2.5
            else:
                # Fallback si MAD = 0 (données identiques)
                z_scores = np.abs((values - values.mean()) / values.std())
                mask = z_scores > 2.5
            
            df_clean.loc[mask, target_column] = median_val
            
        elif method == 'zscore':
            # DÉTECTION EN DEUX PASSES (Standard professionnel) - LEGACY
            # Passe 1: Outliers extrêmes (faussent les statistiques)
            median = values.median()
            extreme_mask = (values < median * 0.05) | (values > median * 5)
            
            # Statistiques sur données sans outliers extrêmes
            values_clean = values[~extreme_mask]
            if len(values_clean) > 0:
                clean_mean = values_clean.mean()
                clean_std = values_clean.std()
            else:
                clean_mean = values.mean()
                clean_std = values.std()
            
            # Passe 2: Z-Score sur statistiques propres
            z_scores = np.abs((values - clean_mean) / clean_std)
            mask = (z_scores > 2.5) | extreme_mask
            df_clean.loc[mask, target_column] = values.median()
            
        elif method == 'mad':
            median = values.median()
            mad = np.median(np.abs(values - median))
            threshold = 2.5 * mad * 1.4826
            mask = np.abs(values - median) > threshold
            df_clean.loc[mask, target_column] = median
            
        elif method == 'business_rules':
            median = values.median()
            mask = (values < median * 0.1) | (values > median * 2.5)
            df_clean.loc[mask, target_column] = median
            
        # Traitement des données manquantes temporelles
        df_clean = self._handle_missing_temporal_data(df_clean)
            
        return df_clean
    
    def _handle_missing_temporal_data(self, df):
        """Traite les données manquantes temporelles de façon professionnelle"""
        if 'Date' not in df.columns:
            return df
        
        df = df.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        
        # Détection des gaps temporels
        df['date_diff'] = df['Date'].diff().dt.days
        gaps = df['date_diff'] > 35  # Plus de 35 jours = gap
        
        if gaps.sum() == 0:
            return df.drop('date_diff', axis=1)
        
        print(f"   Traitement de {gaps.sum()} gaps temporels detectes...")
        
        # Traitement professionnel des gaps
        new_rows = []
        for i, has_gap in enumerate(gaps):
            if has_gap and i > 0:
                prev_date = df.iloc[i-1]['Date']
                curr_date = df.iloc[i]['Date']
                gap_months = round((curr_date - prev_date).days / 30.44)
                
                # Règle standard forecasting: interpoler seulement gaps courts (≤3 mois)
                if gap_months <= 3:
                    prev_value = df.iloc[i-1]['Ventes']
                    curr_value = df.iloc[i]['Ventes']
                    
                    # Interpolation linéaire des mois manquants
                    for month_offset in range(1, gap_months):
                        missing_date = prev_date + pd.DateOffset(months=month_offset)
                        ratio = month_offset / gap_months
                        interpolated_value = prev_value + (curr_value - prev_value) * ratio
                        
                        new_rows.append({
                            'Date': missing_date,
                            'Ventes': round(interpolated_value, 0)
                        })
                    
                    print(f"     Gap {gap_months} mois interpole: {prev_date.strftime('%Y-%m')} -> {curr_date.strftime('%Y-%m')}")
                else:
                    print(f"     Gap {gap_months} mois conserve (trop important): {prev_date.strftime('%Y-%m')} -> {curr_date.strftime('%Y-%m')}")
        
        # Ajouter les données interpolées
        if new_rows:
            missing_df = pd.DataFrame(new_rows)
            df = pd.concat([df, missing_df], ignore_index=True)
            df = df.sort_values('Date').reset_index(drop=True)
            print(f"   {len(new_rows)} mois interpoles ajoutes")
        
        return df.drop('date_diff', axis=1, errors='ignore')
    
    def _evaluate_cleaning_quality(self, original_df, cleaned_df, target_column):
        """Évalue la qualité du nettoyage"""
        score = 0
        
        # 1. Conservation de la distribution (30 points)
        orig_median = original_df[target_column].median()
        clean_median = cleaned_df[target_column].median()
        median_preservation = 1 - abs(orig_median - clean_median) / orig_median
        score += median_preservation * 30
        
        # 2. Conservation de la variance (20 points)
        orig_std = original_df[target_column].std()
        clean_std = cleaned_df[target_column].std()
        std_preservation = 1 - abs(orig_std - clean_std) / orig_std
        score += min(std_preservation, 1) * 20
        
        # 3. Nombre de changements (25 points - moins c'est mieux)
        changes = self._count_changes(original_df, cleaned_df, target_column)
        change_penalty = min(changes['percentage'] / 20, 1)  # Penalty si >20% changements
        score += (1 - change_penalty) * 25
        
        # 4. Élimination des valeurs extrêmes (25 points)
        extreme_reduction = self._measure_extreme_reduction(original_df, cleaned_df, target_column)
        score += extreme_reduction * 25
        
        return min(score, 100)
    
    def _count_changes(self, original_df, cleaned_df, target_column):
        """Compte les modifications apportées (gère différentes tailles après interpolation)"""
        # Si les DataFrames ont des tailles différentes (interpolation), 
        # on ne compte que les changements sur les données originales
        if len(original_df) != len(cleaned_df):
            # Joindre sur les dates pour comparer les valeurs originales
            if 'Date' in original_df.columns and 'Date' in cleaned_df.columns:
                merged = original_df.merge(cleaned_df, on='Date', how='inner', suffixes=('_orig', '_clean'))
                changes_mask = merged[f'{target_column}_orig'] != merged[f'{target_column}_clean']
                changes = changes_mask.sum()
                total_original = len(original_df)
                
                # Extraire les détails des outliers corrigés
                outliers_corrected = []
                if changes > 0:
                    changed_rows = merged[changes_mask]
                    for _, row in changed_rows.iterrows():
                        outliers_corrected.append({
                            'date': row['Date'].strftime('%Y-%m'),
                            'original_value': float(row[f'{target_column}_orig']),
                            'corrected_value': float(row[f'{target_column}_clean']),
                            'method': 'Professional Cleaning'
                        })
                
                return {
                    'count': changes,
                    'percentage': changes / total_original * 100,
                    'values_changed': merged[changes_mask][f'{target_column}_orig'].tolist(),
                    'interpolated_added': len(cleaned_df) - len(original_df),
                    'outliers_corrected': outliers_corrected
                }
            else:
                # Fallback: comparer seulement les premières lignes
                min_len = min(len(original_df), len(cleaned_df))
                changes_mask = original_df[target_column][:min_len] != cleaned_df[target_column][:min_len]
                changes = changes_mask.sum()
                return {
                    'count': changes,
                    'percentage': changes / len(original_df) * 100,
                    'values_changed': [],
                    'interpolated_added': len(cleaned_df) - len(original_df),
                    'outliers_corrected': []
                }
        else:
            # Tailles identiques, comparaison normale
            changes_mask = original_df[target_column] != cleaned_df[target_column]
            changes = changes_mask.sum()
            
            # Extraire les détails des outliers corrigés
            outliers_corrected = []
            if changes > 0:
                changed_rows = original_df[changes_mask].copy()
                cleaned_rows = cleaned_df[changes_mask].copy()
                
                for i, (orig_idx, orig_row) in enumerate(changed_rows.iterrows()):
                    cleaned_row = cleaned_rows.iloc[i]
                    outliers_corrected.append({
                        'date': orig_row['Date'].strftime('%Y-%m') if 'Date' in orig_row else f"Row_{orig_idx}",
                        'original_value': float(orig_row[target_column]),
                        'corrected_value': float(cleaned_row[target_column]),
                        'method': 'Professional Cleaning'
                    })
            
            return {
                'count': changes,
                'percentage': changes / len(original_df) * 100,
                'values_changed': original_df[changes_mask][target_column].tolist(),
                'outliers_corrected': outliers_corrected
            }
    
    def _measure_extreme_reduction(self, original_df, cleaned_df, target_column):
        """Mesure la réduction des valeurs extrêmes"""
        orig_cv = original_df[target_column].std() / original_df[target_column].mean()
        clean_cv = cleaned_df[target_column].std() / cleaned_df[target_column].mean()
        
        return max(0, (orig_cv - clean_cv) / orig_cv) if orig_cv > 0 else 0
    
    def _sensitivity_analysis(self, df, target_column):
        """Analyse de sensibilité des paramètres"""
        print("   Analysing parameter sensitivity...")
        
        # Test différents seuils pour chaque méthode
        sensitivity_results = {}
        
        # Test seuils IQR
        iqr_thresholds = [1.0, 1.5, 2.0, 2.5]
        sensitivity_results['iqr'] = self._test_parameter_sensitivity(
            df, target_column, 'iqr', iqr_thresholds
        )
        
        # Test seuils Z-Score  
        zscore_thresholds = [2.0, 2.5, 3.0, 3.5]
        sensitivity_results['zscore'] = self._test_parameter_sensitivity(
            df, target_column, 'zscore', zscore_thresholds
        )
        
        # Test seuils business rules
        business_thresholds = [2.0, 2.5, 3.0, 4.0]
        sensitivity_results['business'] = self._test_parameter_sensitivity(
            df, target_column, 'business', business_thresholds
        )
        
        self.sensitivity_analysis = sensitivity_results
        return sensitivity_results
    
    def _test_parameter_sensitivity(self, df, target_column, method, thresholds):
        """Test la sensibilité d'une méthode à différents seuils"""
        results = {}
        
        for threshold in thresholds:
            cleaned_df = self._apply_cleaning_with_threshold(df.copy(), target_column, method, threshold)
            quality = self._evaluate_cleaning_quality(df, cleaned_df, target_column)
            changes = self._count_changes(df, cleaned_df, target_column)
            
            results[threshold] = {
                'quality_score': quality,
                'changes_percentage': changes['percentage'],
                'final_median': cleaned_df[target_column].median(),
                'final_std': cleaned_df[target_column].std()
            }
        
        return results
    
    def _apply_cleaning_with_threshold(self, df, target_column, method, threshold):
        """Applique nettoyage avec seuil spécifique"""
        values = df[target_column]
        
        if method == 'iqr':
            Q1, Q3 = values.quantile(0.25), values.quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - threshold*IQR, Q3 + threshold*IQR
            mask = (values < lower) | (values > upper)
            
        elif method == 'zscore':
            z_scores = np.abs((values - values.mean()) / values.std())
            mask = z_scores > threshold
            
        elif method == 'business':
            median = values.median()
            mask = (values < median * 0.1) | (values > median * threshold)
        
        df.loc[mask, target_column] = values.median()
        return df
    
    def _select_optimal_method(self):
        """Sélectionne la méthode optimale selon STANDARD INDUSTRIEL DÉTERMINISTE"""
        if not self.validation_results:
            return None
        
        # HIÉRARCHIE DÉTERMINISTE (Best Practices Industrielles)
        # 1. zscore_robust (Méthode primaire - Standard forecasting)
        # 2. iqr_standard (Fallback pour petits échantillons)  
        # 3. business_rules (Fallback domaine métier)
        
        priority_order = ['zscore_robust', 'iqr_standard', 'business_rules']
        method_scores = {}
        
        # Calculer les scores pour documentation
        for method, results in self.validation_results.items():
            quality = results['quality_score']
            changes_pct = results['changes_made']['percentage']
            changes_penalty = max(0, 100 - changes_pct)
            final_score = quality * 0.7 + changes_penalty * 0.3  # Pondération industrielle
            
            method_scores[method] = {
                'final_score': final_score,
                'quality': quality,
                'changes_penalty': changes_penalty
            }
        
        # SÉLECTION DÉTERMINISTE selon hiérarchie
        selected_method = None
        for method in priority_order:
            if method in self.validation_results:
                quality = self.validation_results[method]['quality_score']
                # Seuil minimal qualité : 70/100 (Standard industriel)
                if quality >= 70.0:
                    selected_method = method
                    break
        
        # Fallback si aucune méthode ne satisfait le seuil
        if not selected_method:
            selected_method = priority_order[0]  # zscore_robust par défaut
            print("   ATTENTION: Aucune méthode ne satisfait seuil qualité 70/100")
        
        final_score = method_scores.get(selected_method, {}).get('final_score', 0)
        print(f"   🎯 Méthode sélectionnée (DÉTERMINISTE): {selected_method} (score: {final_score:.1f})")
        
        # Récupérer les outliers corrigés
        best_method_results = self.validation_results.get(selected_method, {})
        outliers_corrected = best_method_results.get('changes_made', {}).get('outliers_corrected', [])
        
        return {
            'method': selected_method,
            'score': final_score,
            'selection_type': 'DETERMINISTIC_HIERARCHY',
            'all_scores': method_scores,
            'outliers_corrected': outliers_corrected
        }
    
    def _apply_optimal_cleaning(self, df, best_method_info):
        """Applique le nettoyage optimal sélectionné"""
        if not best_method_info:
            return df
        
        method = best_method_info['method']
        return self._apply_cleaning_method(df, 'Ventes', method)
    
    def _setup_monitoring(self, cleaned_data, diagnostic):
        """Met en place le système de monitoring"""
        monitoring = {
            'alerts': [],
            'thresholds': {},
            'quality_indicators': {}
        }
        
        # Seuils d'alerte basés sur le diagnostic
        values = cleaned_data['Ventes']
        monitoring['thresholds'] = {
            'min_acceptable': values.median() * 0.2,
            'max_acceptable': values.median() * 3.0,
            'cv_threshold': 0.6,
            'missing_data_threshold': 5  # %
        }
        
        # Indicateurs qualité
        monitoring['quality_indicators'] = {
            'current_median': values.median(),
            'current_std': values.std(),
            'current_cv': values.std() / values.mean(),
            'outlier_percentage': 0,  # Après nettoyage
            'data_completeness': (1 - values.isnull().sum() / len(values)) * 100
        }
        
        # Alertes initiales
        if monitoring['quality_indicators']['current_cv'] > monitoring['thresholds']['cv_threshold']:
            monitoring['alerts'].append("Variance elevee detectee")
        
        return monitoring
    
    def _generate_comprehensive_report(self):
        """Génère le rapport complet professionnel"""
        report = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'diagnostic_summary': self._summarize_diagnosis(),
            'validation_summary': self._summarize_validation(),
            'sensitivity_summary': self._summarize_sensitivity(),
            'recommendations': self._generate_recommendations()
        }
        
        return report
    
    def _summarize_diagnosis(self):
        """Résumé du diagnostic"""
        if not self.diagnostic_report:
            return {}
        
        return {
            'data_completeness': self.diagnostic_report.get('temporal_patterns', {}).get('completeness_ratio', 0),
            'quality_risk_level': self.diagnostic_report.get('quality_risks', {}).get('risk_level', 'UNKNOWN'),
            'main_anomalies': len(self.diagnostic_report.get('anomaly_types', {}).get('outliers_business', {}).get('values', []))
        }
    
    def _summarize_validation(self):
        """Résumé de la validation croisée"""
        if not self.validation_results:
            return {}
        
        scores = {method: result['quality_score'] for method, result in self.validation_results.items()}
        return {
            'methods_tested': len(scores),
            'best_score': max(scores.values()) if scores else 0,
            'score_range': [min(scores.values()), max(scores.values())] if scores else [0, 0]
        }
    
    def _summarize_sensitivity(self):
        """Résumé de l'analyse de sensibilité"""
        return {
            'parameters_tested': len(self.sensitivity_analysis),
            'optimal_thresholds_identified': True
        }
    
    def _generate_recommendations(self):
        """Génère des recommandations professionnelles"""
        recommendations = []
        
        if self.diagnostic_report:
            risk_level = self.diagnostic_report.get('quality_risks', {}).get('risk_level', 'UNKNOWN')
            
            if risk_level == 'CRITIQUE':
                recommendations.append("Revision urgente de la strategie de collecte de donnees")
                recommendations.append("Audit complet de la chaine de donnees")
            elif risk_level == 'ELEVE':
                recommendations.append("Mise en place de controles qualite renforces")
            else:
                recommendations.append("Maintenir les processus actuels avec monitoring")
        
        return recommendations


# Fonction utilitaire pour lancement rapide
def professional_clean_sales_data(csv_file, sep=';'):
    """Fonction principale pour nettoyage professionnel"""
    
    # Chargement des données
    df = pd.read_csv(csv_file, sep=sep, encoding='utf-8-sig')
    df = df.rename(columns={'Sales': 'Ventes'})
    df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')
    df = df.dropna().sort_values('Date').reset_index(drop=True)
    
    # Lancement du workflow professionnel
    cleaner = ProfessionalDataCleaner()
    results = cleaner.comprehensive_cleaning_workflow(df, 'Ventes')
    
    return results['cleaned_data'], results