# firebase_service.py
import firebase_admin
from firebase_admin import credentials, firestore
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional
import logging

# Logging ayarları
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FirebaseService:
    def __init__(self, credentials_path: str):
        """
        Firebase bağlantısını başlatır
        
        Args:
            credentials_path (str): Firebase service account JSON dosya yolu
        """
        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(credentials_path)
                firebase_admin.initialize_app(cred)
            
            self.db = firestore.client()
            logger.info("Firebase bağlantısı başarılı")
        except Exception as e:
            logger.error(f"Firebase bağlantı hatası: {e}")
            raise

    def get_user_transactions(self, user_id: str, category: str = None) -> pd.DataFrame:
        """
        Kullanıcının işlemlerini çeker ve DataFrame döndürür
        
        Args:
            user_id (str): Kullanıcı ID'si
            category (str, optional): Kategori filtresi
            
        Returns:
            pd.DataFrame: İşlem verileri (date, amount, category)
        """
        try:
            # transactions koleksiyonundan verileri çek
            transactions_ref = self.db.collection('transactions')
            
            # Kullanıcı filtresi
            query = transactions_ref.where('user_id', '==', user_id)
            
            # Kategori filtresi varsa ekle
            if category:
                query = query.where('category', '==', category)
            
            # Tarihe göre sırala
            query = query.order_by('date')
            
            docs = query.stream()
            
            transactions_data = []
            for doc in docs:
                data = doc.to_dict()
                transactions_data.append({
                    'id': doc.id,
                    'date': data.get('date'),
                    'amount': float(data.get('amount', 0) or 0),
                    'category': data.get('category'),
                    'user_id': data.get('user_id')
                })
            
            # DataFrame oluştur
            df = pd.DataFrame(transactions_data)
            
            if not df.empty:
                # Tarih sütununu datetime'a çevir
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.sort_values('date')
                    df.reset_index(drop=True, inplace=True)
                
                logger.info(f"Kullanıcı {user_id} için {len(df)} işlem çekildi")
            else:
                logger.warning(f"Kullanıcı {user_id} için işlem bulunamadı")
            
            return df
            
        except Exception as e:
            logger.error(f"Veri çekme hatası: {e}")
            return pd.DataFrame()

    def get_user_categories(self, user_id: str) -> List[str]:
        """
        Kullanıcının tüm kategorilerini getirir
        
        Args:
            user_id (str): Kullanıcı ID'si
            
        Returns:
            List[str]: Kategori listesi
        """
        try:
            transactions_ref = self.db.collection('transactions')
            query = transactions_ref.where('user_id', '==', user_id)
            docs = query.stream()
            
            categories = set()
            for doc in docs:
                data = doc.to_dict()
                if 'category' in data:
                    categories.add(data['category'])
            
            return list(categories)
            
        except Exception as e:
            logger.error(f"Kategori çekme hatası: {e}")
            return []

    def save_prediction(self, user_id: str, category: str, predictions: Dict, 
                       prediction_date: datetime = None) -> bool:
        """
        Tahmin sonuçlarını Firebase'e kaydeder
        
        Args:
            user_id (str): Kullanıcı ID'si
            category (str): Kategori
            predictions (Dict): Tahmin sonuçları
            prediction_date (datetime, optional): Tahmin tarihi
            
        Returns:
            bool: Kayıt başarı durumu
        """
        try:
            if prediction_date is None:
                prediction_date = datetime.now()
            
            prediction_data = {
                'user_id': user_id,
                'category': category,
                'predictions': predictions,
                'created_at': prediction_date,
                'prediction_for_date': prediction_date
            }
            
            # Harcama tahminleri koleksiyonuna ekle
            doc_ref, write_time = self.db.collection('spending_predictions').add(prediction_data)
            logger.info(f"Tahmin kaydedildi: {doc_ref.id}")
            
            return True
            
        except Exception as e:
            logger.error(f"Tahmin kaydetme hatası: {e}")
            return False

    def get_user_predictions(self, user_id: str, category: str = None, 
                           limit: int = 10) -> List[Dict]:
        """
        Kullanıcının geçmiş tahminlerini getirir
        
        Args:
            user_id (str): Kullanıcı ID'si
            category (str, optional): Kategori filtresi
            limit (int): Maksimum kayıt sayısı
            
        Returns:
            List[Dict]: Tahmin geçmişi
        """
        try:
            predictions_ref = self.db.collection('spending_predictions')
            query = predictions_ref.where('user_id', '==', user_id)
            
            if category:
                query = query.where('category', '==', category)
            
            query = query.order_by('created_at', direction=firestore.Query.DESCENDING)
            query = query.limit(limit)
            
            docs = query.stream()
            
            predictions = []
            for doc in docs:
                data = doc.to_dict()
                data['id'] = doc.id
                predictions.append(data)
            
            return predictions
            
        except Exception as e:
            logger.error(f"Tahmin geçmişi çekme hatası: {e}")
            return []

    def get_user_info(self, user_id: str) -> Optional[Dict]:
        """
        Kullanıcı bilgilerini getirir
        
        Args:
            user_id (str): Kullanıcı ID'si
            
        Returns:
            Optional[Dict]: Kullanıcı bilgileri
        """
        try:
            doc_ref = self.db.collection('users').document(user_id)
            doc = doc_ref.get()
            
            if doc.exists:
                return doc.to_dict()
            else:
                logger.warning(f"Kullanıcı bulunamadı: {user_id}")
                return None
                
        except Exception as e:
            logger.error(f"Kullanıcı bilgisi çekme hatası: {e}")
            return None

    def update_user_prediction_stats(self, user_id: str, category: str) -> bool:
        """
        Kullanıcının tahmin istatistiklerini günceller
        
        Args:
            user_id (str): Kullanıcı ID'si
            category (str): Kategori
            
        Returns:
            bool: Güncelleme başarı durumu
        """
        try:
            user_ref = self.db.collection('users').document(user_id)
            
            # Mevcut kullanıcı verilerini al
            user_doc = user_ref.get()
            if user_doc.exists:
                user_data = user_doc.to_dict()
                
                # Tahmin sayaçlarını güncelle
                prediction_stats = user_data.get('prediction_stats', {})
                category_count = prediction_stats.get(category, 0)
                prediction_stats[category] = category_count + 1
                
                # Toplam tahmin sayısı
                total_predictions = prediction_stats.get('total', 0)
                prediction_stats['total'] = total_predictions + 1
                
                # Son tahmin tarihi
                prediction_stats['last_prediction'] = datetime.now()
                
                # Güncelle
                user_ref.update({
                    'prediction_stats': prediction_stats
                })
                
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"İstatistik güncelleme hatası: {e}")
            return False