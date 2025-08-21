# prediction_models.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Model imports
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

import logging

logger = logging.getLogger(__name__)

class PredictionModels:
    def __init__(self):
        """Tahmin modellerini başlatır"""
        self.scaler = StandardScaler()
        self.models_info = {
            'prophet': 'Facebook Prophet - Zaman serisi tahmini',
            'arima': 'ARIMA - Otoregresif entegre hareketli ortalama',
            'regression': 'Doğrusal Regresyon - Basit trend tahmini',
            'lstm': 'LSTM - Derin öğrenme zaman serisi'
        }
        # Kategori -> önerilen modeller eşleşmesi
        self.category_model_mapping = {
            'ulaşım': ['prophet', 'arima', 'regression'],
            'enerji_tüketimi': ['prophet', 'arima', 'lstm'],
            'gıda': ['prophet', 'regression', 'arima'],
            'giyim': ['regression', 'prophet'],
            'barınma_konaklama': ['prophet', 'arima', 'regression'],
            'alışveriş_elektronik': ['regression', 'prophet'],
            'hobi_eğlence': ['prophet', 'regression'],
            'eğitim_kırtasiye': ['regression', 'prophet'],
            'diğer_harcamalar': ['regression']
        }

    def prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Veriyi modeller için hazırlar
        
        Args:
            df (pd.DataFrame): Ham veri
            
        Returns:
            pd.DataFrame: İşlenmiş veri
        """
        if df.empty:
            return df
        
        # Tarih sütununu kontrol et
        if 'date' not in df.columns:
            logger.error("Veri setinde 'date' sütunu bulunamadı")
            return pd.DataFrame()
        
        # Tarihe göre sırala ve index'i reset et
        df = df.sort_values('date').reset_index(drop=True)
        
        # Boş değerleri temizle
        df = df.dropna(subset=['date', 'amount'])
        
        # Negatif değerleri pozitif yap (harcama miktarları)
        df['amount'] = df['amount'].abs()
        
        return df

    def prophet_forecast(self, df: pd.DataFrame, periods: int = 1) -> dict:
        """
        Prophet model ile tahmin yapar
        
        Args:
            df (pd.DataFrame): Veri seti
            periods (int): Tahmin edilecek dönem sayısı
            
        Returns:
            dict: Tahmin sonuçları
        """
        try:
            if df.empty or len(df) < 2:
                return {'error': 'Yetersiz veri', 'prediction': None}
            
            # Prophet için veriyi hazırla
            prophet_df = df[['date', 'amount']].copy()
            prophet_df.columns = ['ds', 'y']
            
            # Model oluştur ve eğit
            model = Prophet(
                daily_seasonality=False,
                weekly_seasonality=True if len(prophet_df) > 14 else False,
                yearly_seasonality=True if len(prophet_df) > 365 else False,
                interval_width=0.80
            )
            
            model.fit(prophet_df)
            
            # Gelecek tahminleri yap
            future = model.make_future_dataframe(periods=periods)
            forecast = model.predict(future)
            
            # Son tahmini al
            last_prediction = forecast.iloc[-1]['yhat']
            
            return {
                'prediction': max(0, round(last_prediction, 2)),
                'confidence_interval': {
                    'lower': max(0, round(forecast.iloc[-1]['yhat_lower'], 2)),
                    'upper': max(0, round(forecast.iloc[-1]['yhat_upper'], 2))
                },
                'model_info': 'Facebook Prophet'
            }
            
        except Exception as e:
            logger.error(f"Prophet tahmin hatası: {e}")
            return {'error': str(e), 'prediction': None}

    def arima_forecast(self, df: pd.DataFrame, periods: int = 1) -> dict:
        """
        ARIMA model ile tahmin yapar
        
        Args:
            df (pd.DataFrame): Veri seti
            periods (int): Tahmin edilecek dönem sayısı
            
        Returns:
            dict: Tahmin sonuçları
        """
        try:
            if df.empty or len(df) < 5:
                return {'error': 'Yetersiz veri', 'prediction': None}
            
            # Zaman serisi oluştur
            ts_data = df.set_index('date')['amount']
            
            # Otomatik ARIMA parametrelerini belirle
            # Basit yaklaşım: (1,1,1)
            try:
                model = ARIMA(ts_data, order=(1, 1, 1))
                fitted_model = model.fit()
                
                # Tahmin yap
                forecast = fitted_model.forecast(steps=periods)
                prediction = forecast.iloc[0] if hasattr(forecast, 'iloc') else forecast[0]
                
                return {
                    'prediction': max(0, round(prediction, 2)),
                    'model_info': 'ARIMA(1,1,1)',
                    'aic': round(fitted_model.aic, 2)
                }
                
            except:
                # ARIMA başarısız olursa basit ortalama al
                prediction = ts_data.tail(min(7, len(ts_data))).mean()
                return {
                    'prediction': max(0, round(prediction, 2)),
                    'model_info': 'Moving Average (ARIMA fallback)'
                }
            
        except Exception as e:
            logger.error(f"ARIMA tahmin hatası: {e}")
            return {'error': str(e), 'prediction': None}

    def linear_regression_forecast(self, df: pd.DataFrame) -> dict:
        """
        Doğrusal regresyon ile tahmin yapar
        
        Args:
            df (pd.DataFrame): Veri seti
            
        Returns:
            dict: Tahmin sonuçları
        """
        try:
            if df.empty or len(df) < 2:
                return {'error': 'Yetersiz veri', 'prediction': None}
            
            # Zaman özelliği oluştur (günler olarak)
            df = df.copy()
            df['days_from_start'] = (df['date'] - df['date'].min()).dt.days
            
            X = df[['days_from_start']]
            y = df['amount']
            
            # Model eğit
            model = LinearRegression()
            model.fit(X, y)
            
            # Bir sonraki günü tahmin et
            next_day = df['days_from_start'].max() + 1
            prediction = model.predict([[next_day]])[0]
            
            # R² skoru hesapla
            r2_score = model.score(X, y)
            
            return {
                'prediction': max(0, round(prediction, 2)),
                'model_info': 'Linear Regression',
                'r2_score': round(r2_score, 3),
                'trend': 'increasing' if model.coef_[0] > 0 else 'decreasing'
            }
            
        except Exception as e:
            logger.error(f"Linear Regression tahmin hatası: {e}")
            return {'error': str(e), 'prediction': None}

    def create_lstm_sequences(self, data: np.array, sequence_length: int = 7):
        """LSTM için sekans verisi oluşturur"""
        sequences = []
        targets = []
        
        for i in range(len(data) - sequence_length):
            sequences.append(data[i:i + sequence_length])
            targets.append(data[i + sequence_length])
        
        return np.array(sequences), np.array(targets)

    def lstm_forecast(self, df: pd.DataFrame) -> dict:
        """
        LSTM model ile tahmin yapar
        
        Args:
            df (pd.DataFrame): Veri seti
            
        Returns:
            dict: Tahmin sonuçları
        """
        try:
            if df.empty or len(df) < 10:
                return {'error': 'LSTM için yetersiz veri (min 10 gün)', 'prediction': None}
            
            # Veriyi hazırla
            amounts = df['amount'].values.reshape(-1, 1)
            scaled_amounts = self.scaler.fit_transform(amounts)
            
            sequence_length = min(7, len(df) - 3)
            
            if len(df) <= sequence_length:
                # Yetersiz veri varsa basit ortalama döndür
                prediction = df['amount'].tail(3).mean()
                return {
                    'prediction': max(0, round(prediction, 2)),
                    'model_info': 'Simple Average (LSTM fallback)'
                }
            
            # LSTM sekansları oluştur
            X, y = self.create_lstm_sequences(scaled_amounts.flatten(), sequence_length)
            
            if len(X) < 3:
                prediction = df['amount'].tail(3).mean()
                return {
                    'prediction': max(0, round(prediction, 2)),
                    'model_info': 'Simple Average (LSTM fallback)'
                }
            
            # X'i LSTM için reshape et
            X = X.reshape((X.shape[0], X.shape[1], 1))
            
            # Model oluştur
            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
                Dropout(0.2),
                LSTM(50, return_sequences=False),
                Dropout(0.2),
                Dense(25),
                Dense(1)
            ])
            
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            
            # Modeli eğit (az epoch ile hızlı eğitim)
            model.fit(X, y, epochs=50, batch_size=1, verbose=0)
            
            # Tahmin yap
            last_sequence = scaled_amounts[-sequence_length:].reshape(1, sequence_length, 1)
            scaled_prediction = model.predict(last_sequence, verbose=0)[0][0]
            
            # Ölçeklendirmeyi geri al
            prediction = self.scaler.inverse_transform([[scaled_prediction]])[0][0]
            
            return {
                'prediction': max(0, round(prediction, 2)),
                'model_info': 'LSTM Neural Network',
                'sequence_length': sequence_length
            }
            
        except Exception as e:
            logger.error(f"LSTM tahmin hatası: {e}")
            # Hata durumunda basit ortalama döndür
            if not df.empty:
                prediction = df['amount'].tail(min(7, len(df))).mean()
                return {
                    'prediction': max(0, round(prediction, 2)),
                    'model_info': 'Simple Average (LSTM error fallback)'
                }
            return {'error': str(e), 'prediction': None}

    def ensemble_prediction(self, predictions: dict) -> dict:
        """
        Tüm model tahminlerini birleştirerek ensemble tahmin yapar
        
        Args:
            predictions (dict): Tüm model tahminleri
            
        Returns:
            dict: Ensemble tahmin
        """
        try:
            valid_predictions = []
            weights = []
            
            # Geçerli tahminleri topla
            for model, result in predictions.items():
                if isinstance(result, dict) and 'prediction' in result and result['prediction'] is not None:
                    valid_predictions.append(result['prediction'])
                    
                    # Model ağırlıkları (Prophet ve LSTM'e daha fazla ağırlık)
                    if model == 'prophet':
                        weights.append(0.35)
                    elif model == 'lstm':
                        weights.append(0.30)
                    elif model == 'arima':
                        weights.append(0.20)
                    elif model == 'regression':
                        weights.append(0.15)
                    else:
                        weights.append(0.10)
            
            if not valid_predictions:
                return {'error': 'Geçerli tahmin bulunamadı', 'prediction': None}
            
            # Ağırlıkları normalize et
            weights = np.array(weights[:len(valid_predictions)])
            weights = weights / weights.sum()
            
            # Ağırlıklı ortalama hesapla
            ensemble_pred = np.average(valid_predictions, weights=weights)
            
            return {
                'prediction': max(0, round(ensemble_pred, 2)),
                'model_info': 'Ensemble (Weighted Average)',
                'component_count': len(valid_predictions),
                'individual_predictions': dict(zip(
                    [k for k in predictions.keys() if isinstance(predictions[k], dict) and 
                     predictions[k].get('prediction') is not None][:len(valid_predictions)],
                    valid_predictions
                ))
            }
            
        except Exception as e:
            logger.error(f"Ensemble tahmin hatası: {e}")
            return {'error': str(e), 'prediction': None}

    def predict_all_models(self, df: pd.DataFrame) -> dict:
        """
        Tüm modeller ile tahmin yapar
        
        Args:
            df (pd.DataFrame): Veri seti
            
        Returns:
            dict: Tüm model tahminleri
        """
        # Veriyi hazırla
        prepared_df = self.prepare_data(df)
        
        if prepared_df.empty:
            return {
                'prophet': {'error': 'Veri yok', 'prediction': None},
                'arima': {'error': 'Veri yok', 'prediction': None},
                'regression': {'error': 'Veri yok', 'prediction': None},
                'lstm': {'error': 'Veri yok', 'prediction': None}
            }
        
        predictions = {}
        
        # Her model için tahmin yap
        logger.info("Prophet tahmin yapılıyor...")
        predictions['prophet'] = self.prophet_forecast(prepared_df)
        
        logger.info("ARIMA tahmin yapılıyor...")
        predictions['arima'] = self.arima_forecast(prepared_df)
        
        logger.info("Linear Regression tahmin yapılıyor...")
        predictions['regression'] = self.linear_regression_forecast(prepared_df)
        
        logger.info("LSTM tahmin yapılıyor...")
        predictions['lstm'] = self.lstm_forecast(prepared_df)
        
        # Ensemble tahmin ekle
        logger.info("Ensemble tahmin yapılıyor...")
        predictions['ensemble'] = self.ensemble_prediction(predictions)
        
        return predictions

    def get_recommended_models_for_category(self, category: str, data_count: int) -> list:
        """Kategoriye ve veri sayısına göre önerilen modelleri döndürür"""
        base = self.category_model_mapping.get(category, ['regression', 'prophet'])
        # Veri miktarına göre ince ayar
        if data_count < 7:
            return ['regression']
        if data_count < 30:
            # Orta veri: Prophet öncelikli
            ordered = [m for m in ['prophet', 'regression', 'arima', 'lstm'] if m in base]
            return ordered or base
        # Yeterli veri
        ordered = [m for m in ['prophet', 'lstm', 'arima', 'regression'] if m in base]
        return ordered or base

    def get_category_explanation(self, category: str) -> str:
        """Kategori için kısa açıklama verir"""
        explanations = {
            'ulaşım': 'Ulaşım harcamaları haftalık döngüler gösterebilir.',
            'enerji_tüketimi': 'Enerji tüketiminde mevsimsellik ve trend etkisi olabilir.',
            'gıda': 'Gıda harcamaları düzenli ve düşük oynaklıktadır.',
            'giyim': 'Giyim dönemsel kampanyalara bağlı dalgalanabilir.',
            'barınma_konaklama': 'Barınma masrafları genelde sabit ve trend içerir.',
            'alışveriş_elektronik': 'Elektronik harcamaları düzensiz ve sıçramalı olabilir.',
            'hobi_eğlence': 'Hobi harcamaları hafta sonları artış gösterebilir.',
            'eğitim_kırtasiye': 'Eğitim masrafları dönemsel yoğunluk barındırır.',
            'diğer_harcamalar': 'Çeşitli düzensiz kalemleri içerir.'
        }
        return explanations.get(category, 'Bu kategori için genel harcama tahmini uygulanır.')

    def predict_with_recommended_models(self, df: pd.DataFrame, category: str) -> dict:
        """Önerilen modellere göre tahmin yapar ve açıklamayı döndürür"""
        prepared_df = self.prepare_data(df)
        all_predictions = self.predict_all_models(prepared_df)
        recommended = self.get_recommended_models_for_category(category, len(prepared_df))
        # Sadece önerilenlerin mevcut tahminlerini al, yoksa tümünü döndür
        filtered = {k: v for k, v in all_predictions.items() if k in recommended}
        predictions = filtered if filtered else all_predictions
        return {
            'predictions': predictions,
            'recommended_models': recommended,
            'category_explanation': self.get_category_explanation(category)
        }

    def get_model_recommendations(self, df: pd.DataFrame, predictions: dict) -> dict:
        """
        Model performansına dayalı öneriler verir
        
        Args:
            df (pd.DataFrame): Veri seti
            predictions (dict): Tahmin sonuçları
            
        Returns:
            dict: Model önerileri
        """
        recommendations = {
            'data_quality': 'good' if len(df) >= 30 else 'limited',
            'recommended_model': 'ensemble',
            'notes': []
        }
        
        if len(df) < 7:
            recommendations['notes'].append("Az veri - Basit modeller önerilir")
            recommendations['recommended_model'] = 'regression'
        elif len(df) < 30:
            recommendations['notes'].append("Orta seviye veri - Prophet önerilir")
            recommendations['recommended_model'] = 'prophet'
        else:
            recommendations['notes'].append("Yeterli veri - Ensemble model önerilir")
        
        # Model başarı durumlarını kontrol et
        successful_models = []
        for model, result in predictions.items():
            if isinstance(result, dict) and result.get('prediction') is not None:
                successful_models.append(model)
        
        recommendations['successful_models'] = successful_models
        recommendations['model_count'] = len(successful_models)
        
        return recommendations