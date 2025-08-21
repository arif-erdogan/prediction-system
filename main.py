# main.py - FastAPI Uygulaması
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Dict, List, Union
import logging
from datetime import datetime, timedelta
import os
import json
import asyncio

# Local imports
from firebase_service import FirebaseService
from prediction_models import PredictionModels

# Logging ayarları
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# FastAPI uygulaması
app = FastAPI(
    title="Harcama Tahmin API",
    description="Firebase entegrasyonlu makine öğrenmesi tahmin sistemi",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Üretimde belirli domainleri belirtin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global servis nesneleri
firebase_service = None
prediction_models = PredictionModels()

@app.on_event("startup")
async def startup_event():
    """Uygulama başlatıldığında çalışır"""
    global firebase_service
    try:
        # Logs dizinini oluştur
        os.makedirs('logs', exist_ok=True)
        
        # Firebase credentials dosya yolunu environment'dan al
        credentials_path = os.getenv('FIREBASE_CREDENTIALS_PATH', 'firebase-credentials.json')
        
        if not os.path.exists(credentials_path):
            logger.error(f"Firebase credentials dosyası bulunamadı: {credentials_path}")
            raise FileNotFoundError("Firebase credentials dosyası gerekli")
        
        firebase_service = FirebaseService(credentials_path)
        logger.info("Firebase servisi başarıyla başlatıldı")
        logger.info("Makine öğrenmesi modelleri yüklendi")
        
    except Exception as e:
        logger.error(f"Startup hatası: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Uygulama kapatıldığında çalışır"""
    logger.info("Uygulama kapatılıyor...")

# Pydantic modeller
class PredictionRequest(BaseModel):
    user_id: str = Field(..., description="Kullanıcı ID'si", min_length=1)
    category: str = Field(..., description="Harcama kategorisi", min_length=1)
    
    @field_validator('user_id', 'category')
    def validate_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Boş değer olamaz')
        return v.strip()
    
    model_config = {
        'json_schema_extra': {
            "example": {
                "user_id": "user123",
                "category": "gıda"
            }
        }
    }

class MultiplePredictionRequest(BaseModel):
    user_id: str = Field(..., description="Kullanıcı ID'si", min_length=1)
    categories: List[str] = Field(..., description="Harcama kategorileri listesi", min_items=1)
    
    @field_validator('categories')
    def validate_categories(cls, v):
        if not v:
            raise ValueError('En az bir kategori gerekli')
        return [cat.strip() for cat in v if cat.strip()]

class PredictionResponse(BaseModel):
    user_id: str
    category: str
    predictions: Dict
    data_info: Dict
    recommendations: Optional[Dict] = None
    timestamp: datetime
    success: bool
    message: Optional[str] = None

class HistoryResponse(BaseModel):
    user_id: str
    category: Optional[str] = None
    predictions: List[Dict]
    total_count: int

class UserCategoriesResponse(BaseModel):
    user_id: str
    categories: List[str]
    total_categories: int

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    timestamp: datetime
    path: str

# Hata yakalayıcılar
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content=jsonable_encoder(ErrorResponse(
            error="Geçersiz veri",
            detail=str(exc),
            timestamp=datetime.now(),
            path=str(request.url)
        ))
    )

@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content=jsonable_encoder(ErrorResponse(
            error="Dosya bulunamadı",
            detail=str(exc),
            timestamp=datetime.now(),
            path=str(request.url)
        ))
    )

@app.get("/")
async def root():
    """Ana endpoint - API durumu"""
    return {
        "message": "Harcama Tahmin API",
        "version": "1.0.0",
        "status": "active",
        "timestamp": datetime.now(),
        "endpoints": {
            "predict": "/predict - POST - Tahmin yap",
            "predict_multiple": "/predict-multiple - POST - Çoklu kategori tahmin",
            "history": "/history/{user_id} - GET - Tahmin geçmişi",
            "categories": "/categories/{user_id} - GET - Kullanıcı kategorileri",
            "category_info": "/category-info/{category} - GET - Kategori bilgileri",
            "health": "/health - GET - Sistem durumu",
            "docs": "/docs - Swagger UI",
            "redoc": "/redoc - ReDoc"
        },
        "supported_categories": [
            "ulaşım", "enerji_tüketimi", "gıda", "giyim", 
            "barınma_konaklama", "alışveriş_elektronik", 
            "hobi_eğlence", "eğitim_kırtasiye", "diğer_harcamalar"
        ]
    }

@app.get("/health")
async def health_check():
    """Sistem sağlık kontrolü"""
    try:
        # Firebase bağlantı testi
        firebase_status = "connected" if firebase_service else "disconnected"
        
        # Model durumu testi
        model_status = "loaded"
        if firebase_service:
            try:
                # Test kullanıcısı ile basit kontrol
                test_categories = firebase_service.get_user_categories("health_check_user")
                firebase_status = "connected"
            except Exception as e:
                firebase_status = f"error: {str(e)[:50]}"
        
        health_data = {
            "status": "healthy" if firebase_status == "connected" else "degraded",
            "timestamp": datetime.now(),
            "services": {
                "firebase": firebase_status,
                "models": model_status,
                "api": "running"
            },
            "uptime": "active",
            "version": "1.0.0"
        }
        
        status_code = 200 if health_data["status"] == "healthy" else 503
        return JSONResponse(content=jsonable_encoder(health_data), status_code=status_code)
        
    except Exception as e:
        return JSONResponse(
            content=jsonable_encoder({
                "status": "unhealthy",
                "timestamp": datetime.now(),
                "error": str(e)
            }),
            status_code=503
        )

@app.post("/predict", response_model=PredictionResponse)
async def predict_spending(request: PredictionRequest, background_tasks: BackgroundTasks):
    """
    Harcama tahmini yapar
    
    Args:
        request (PredictionRequest): Tahmin isteği
        background_tasks (BackgroundTasks): Arka plan görevleri
        
    Returns:
        PredictionResponse: Tahmin sonuçları
    """
    try:
        logger.info(f"Tahmin isteği alındı: {request.user_id} - {request.category}")
        
        if not firebase_service:
            raise HTTPException(status_code=500, detail="Firebase servisi kullanılamıyor")
        
        # Firebase'den kullanıcı verilerini çek
        user_data = firebase_service.get_user_transactions(request.user_id, request.category)
        
        if user_data.empty:
            return PredictionResponse(
                user_id=request.user_id,
                category=request.category,
                predictions={},
                data_info={
                    'message': f'{request.category} kategorisi için veri bulunamadı', 
                    'count': 0,
                    'suggestion': 'Önce bu kategoride harcama kayıtları eklemelisiniz'
                },
                timestamp=datetime.now(),
                success=False,
                message="Yetersiz veri - En az 2 kayıt gerekli"
            )
        
        # Kategori bazlı tahmin yap
        prediction_result = prediction_models.predict_with_recommended_models(user_data, request.category)
        predictions = prediction_result.get('predictions', {})
        
        # Veri bilgilerini hazırla
        data_info = {
            'record_count': len(user_data),
            'date_range': {
                'start': user_data['date'].min().isoformat() if not user_data.empty else None,
                'end': user_data['date'].max().isoformat() if not user_data.empty else None,
                'days_covered': (user_data['date'].max() - user_data['date'].min()).days if len(user_data) > 1 else 0
            },
            'amount_stats': {
                'average': round(user_data['amount'].mean(), 2) if not user_data.empty else 0,
                'total': round(user_data['amount'].sum(), 2) if not user_data.empty else 0,
                'min': round(user_data['amount'].min(), 2) if not user_data.empty else 0,
                'max': round(user_data['amount'].max(), 2) if not user_data.empty else 0,
                'std': round(user_data['amount'].std(), 2) if not user_data.empty else 0
            },
            'recommended_models': prediction_result.get('recommended_models', []),
            'category_explanation': prediction_result.get('category_explanation', ''),
            'data_quality': 'good' if len(user_data) >= 30 else 'limited' if len(user_data) >= 7 else 'poor'
        }
        
        # Model önerilerini hazırla
        recommendations = prediction_models.get_model_recommendations(user_data, predictions)
        recommendations['category_specific'] = True
        recommendations['explanation'] = prediction_result.get('category_explanation', '')
        recommendations['next_steps'] = []
        
        if len(user_data) < 7:
            recommendations['next_steps'].append("Daha iyi tahmin için en az 7 günlük veri toplayın")
        if len(user_data) < 30:
            recommendations['next_steps'].append("Gelişmiş analiz için 30+ günlük veri önerilir")
            
        # Tahmin başarı kontrolü
        successful_predictions = {
            k: v for k, v in predictions.items() 
            if isinstance(v, dict) and v.get('prediction') is not None
        }
        
        success = len(successful_predictions) > 0
        message = f"{request.category} kategorisi için {len(successful_predictions)} model ile tahmin yapıldı"
        
        if not success:
            message = "Tahmin yapılamadı - Veri yetersiz veya model hatası"
        
        # Tahmin sonuçlarını arka planda Firebase'e kaydet
        if successful_predictions:
            background_tasks.add_task(
                save_prediction_background,
                request.user_id,
                request.category,
                successful_predictions
            )
        
        return PredictionResponse(
            user_id=request.user_id,
            category=request.category,
            predictions=predictions,
            data_info=data_info,
            recommendations=recommendations,
            timestamp=datetime.now(),
            success=success,
            message=message
        )
        
    except Exception as e:
        logger.error(f"Tahmin hatası: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Tahmin yapılamadı: {str(e)}")

async def save_prediction_background(user_id: str, category: str, predictions: dict):
    """Arka planda tahmin sonuçlarını Firebase'e kaydet"""
    try:
        # Sadece başarılı tahminleri kaydet
        clean_predictions = {}
        for model, result in predictions.items():
            if isinstance(result, dict) and result.get('prediction') is not None:
                clean_predictions[model] = {
                    'prediction': result['prediction'],
                    'model_info': result.get('model_info', model),
                    'confidence': result.get('confidence_interval'),
                    'r2_score': result.get('r2_score'),
                    'aic': result.get('aic')
                }
        
        if clean_predictions:
            save_success = firebase_service.save_prediction(user_id, category, clean_predictions)
            if save_success:
                firebase_service.update_user_prediction_stats(user_id, category)
                logger.info(f"Tahmin başarıyla kaydedildi: {user_id} - {category}")
            else:
                logger.warning(f"Tahmin kaydedilemedi: {user_id} - {category}")
            
    except Exception as e:
        logger.error(f"Arka plan kaydetme hatası: {e}")

@app.get("/categories/{user_id}", response_model=UserCategoriesResponse)
async def get_user_categories(user_id: str):
    """
    Kullanıcının tüm kategorilerini getirir
    
    Args:
        user_id (str): Kullanıcı ID'si
        
    Returns:
        UserCategoriesResponse: Kullanıcı kategorileri
    """
    try:
        if not firebase_service:
            raise HTTPException(status_code=500, detail="Firebase servisi kullanılamıyor")
            
        categories = firebase_service.get_user_categories(user_id)
        
        return UserCategoriesResponse(
            user_id=user_id,
            categories=sorted(categories),  # Alfabetik sırala
            total_categories=len(categories)
        )
        
    except Exception as e:
        logger.error(f"Kategori listeleme hatası: {e}")
        raise HTTPException(status_code=500, detail=f"Kategoriler getirilemedi: {str(e)}")

@app.get("/history/{user_id}")
async def get_prediction_history(
    user_id: str, 
    category: Optional[str] = Query(None, description="Kategori filtresi"),
    limit: int = Query(10, ge=1, le=100, description="Maksimum kayıt sayısı")
):
    """
    Kullanıcının tahmin geçmişini getirir
    
    Args:
        user_id (str): Kullanıcı ID'si
        category (str, optional): Kategori filtresi
        limit (int): Maksimum kayıt sayısı
        
    Returns:
        HistoryResponse: Tahmin geçmişi
    """
    try:
        if not firebase_service:
            raise HTTPException(status_code=500, detail="Firebase servisi kullanılamıyor")
            
        predictions = firebase_service.get_user_predictions(user_id, category, limit)
        
        # Tarihleri string'e çevir
        for pred in predictions:
            if 'created_at' in pred and hasattr(pred['created_at'], 'isoformat'):
                pred['created_at'] = pred['created_at'].isoformat()
            if 'prediction_for_date' in pred and hasattr(pred['prediction_for_date'], 'isoformat'):
                pred['prediction_for_date'] = pred['prediction_for_date'].isoformat()
        
        return HistoryResponse(
            user_id=user_id,
            category=category,
            predictions=predictions,
            total_count=len(predictions)
        )
        
    except Exception as e:
        logger.error(f"Geçmiş getirme hatası: {e}")
        raise HTTPException(status_code=500, detail=f"Geçmiş getirilemedi: {str(e)}")

@app.get("/category-info/{category}")
async def get_category_info(category: str):
    """
    Kategori hakkında bilgi ve önerilen modelleri getirir
    
    Args:
        category (str): Harcama kategorisi
        
    Returns:
        dict: Kategori bilgileri
    """
    try:
        recommended_models = prediction_models.get_recommended_models_for_category(category, 30)
        explanation = prediction_models.get_category_explanation(category)
        
        return {
            'category': category,
            'explanation': explanation,
            'recommended_models': recommended_models,
            'model_descriptions': {
                model: prediction_models.models_info.get(model, model) 
                for model in recommended_models
            },
            'all_supported_categories': list(prediction_models.category_model_mapping.keys()),
            'data_requirements': {
                'minimum': '2 kayıt',
                'recommended': '30+ kayıt',
                'optimal': '60+ kayıt'
            }
        }
        
    except Exception as e:
        logger.error(f"Kategori bilgisi hatası: {e}")
        raise HTTPException(status_code=500, detail=f"Kategori bilgisi alınamadı: {str(e)}")

@app.post("/predict-multiple")
async def predict_multiple_categories(request: MultiplePredictionRequest, background_tasks: BackgroundTasks):
    """
    Birden fazla kategori için tahmin yapar
    
    Args:
        request (MultiplePredictionRequest): Çoklu tahmin isteği
        background_tasks (BackgroundTasks): Arka plan görevleri
        
    Returns:
        dict: Çoklu kategori tahminleri
    """
    try:
        if not firebase_service:
            raise HTTPException(status_code=500, detail="Firebase servisi kullanılamıyor")
            
        logger.info(f"Çoklu tahmin isteği: {request.user_id} - {len(request.categories)} kategori")
        
        results = {}
        
        for category in request.categories:
            try:
                # Her kategori için ayrı tahmin yap
                user_data = firebase_service.get_user_transactions(request.user_id, category)
                
                if not user_data.empty:
                    prediction_result = prediction_models.predict_with_recommended_models(user_data, category)
                    predictions = prediction_result.get('predictions', {})
                    
                    # Başarılı tahminleri filtrele
                    successful_predictions = {
                        k: v for k, v in predictions.items() 
                        if isinstance(v, dict) and v.get('prediction') is not None
                    }
                    
                    results[category] = {
                        'predictions': predictions,
                        'data_count': len(user_data),
                        'recommended_models': prediction_result.get('recommended_models', []),
                        'explanation': prediction_result.get('category_explanation', ''),
                        'success': len(successful_predictions) > 0,
                        'successful_model_count': len(successful_predictions),
                        'data_quality': 'good' if len(user_data) >= 30 else 'limited' if len(user_data) >= 7 else 'poor'
                    }
                    
                    # Arka planda kaydet
                    if successful_predictions:
                        background_tasks.add_task(save_prediction_background, request.user_id, category, successful_predictions)
                        
                else:
                    results[category] = {
                        'predictions': {},
                        'data_count': 0,
                        'success': False,
                        'message': 'Veri bulunamadı',
                        'suggestion': 'Bu kategoride harcama kayıtları ekleyin'
                    }
                    
            except Exception as e:
                logger.error(f"Kategori {category} tahmin hatası: {e}")
                results[category] = {
                    'predictions': {},
                    'success': False,
                    'error': str(e),
                    'message': 'Tahmin yapılamadı'
                }
        
        # Özet istatistikleri
        successful_categories = [cat for cat, result in results.items() if result.get('success', False)]
        total_predictions = sum(result.get('successful_model_count', 0) for result in results.values())
        
        return {
            'user_id': request.user_id,
            'results': results,
            'timestamp': datetime.now(),
            'summary': {
                'total_categories': len(request.categories),
                'successful_categories': len(successful_categories),
                'failed_categories': len(request.categories) - len(successful_categories),
                'total_predictions': total_predictions,
                'success_rate': round(len(successful_categories) / len(request.categories) * 100, 1)
            },
            'successful_categories': successful_categories
        }
        
    except Exception as e:
        logger.error(f"Çoklu tahmin hatası: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Çoklu tahmin yapılamadı: {str(e)}")

@app.get("/user/{user_id}/stats")
async def get_user_stats(user_id: str):
    """Kullanıcı istatistiklerini getirir"""
    try:
        if not firebase_service:
            raise HTTPException(status_code=500, detail="Firebase servisi kullanılamıyor")
            
        # Kullanıcı bilgilerini al
        user_info = firebase_service.get_user_info(user_id)
        
        # Kategorileri al
        categories = firebase_service.get_user_categories(user_id)
        
        # Her kategori için veri sayısını al
        category_stats = {}
        total_transactions = 0
        
        for category in categories:
            transactions = firebase_service.get_user_transactions(user_id, category)
            category_stats[category] = {
                'transaction_count': len(transactions),
                'total_amount': round(transactions['amount'].sum(), 2) if not transactions.empty else 0,
                'avg_amount': round(transactions['amount'].mean(), 2) if not transactions.empty else 0,
                'data_quality': 'good' if len(transactions) >= 30 else 'limited' if len(transactions) >= 7 else 'poor'
            }
            total_transactions += len(transactions)
        
        # Tahmin geçmişi
        recent_predictions = firebase_service.get_user_predictions(user_id, limit=5)
        
        return {
            'user_id': user_id,
            'user_info': user_info,
            'stats': {
                'total_categories': len(categories),
                'total_transactions': total_transactions,
                'categories_with_good_data': len([c for c in category_stats.values() if c['data_quality'] == 'good']),
                'recent_prediction_count': len(recent_predictions)
            },
            'category_breakdown': category_stats,
            'recent_predictions': recent_predictions[:3],  # Son 3 tahmin
            'recommendations': {
                'ready_for_prediction': [cat for cat, stats in category_stats.items() if stats['data_quality'] in ['good', 'limited']],
                'need_more_data': [cat for cat, stats in category_stats.items() if stats['data_quality'] == 'poor']
            }
        }
        
    except Exception as e:
        logger.error(f"Kullanıcı istatistik hatası: {e}")
        raise HTTPException(status_code=500, detail=f"İstatistikler alınamadı: {str(e)}")

@app.delete("/predictions/{user_id}")
async def delete_user_predictions(user_id: str, category: Optional[str] = Query(None)):
    """Kullanıcının tahmin geçmişini temizler (test/debug amaçlı)"""
    try:
        if not firebase_service:
            raise HTTPException(status_code=500, detail="Firebase servisi kullanılamıyor")
            
        # Bu endpoint sadece development ortamında kullanılmalı
        # Üretimde güvenlik kontrolü ekleyin
        
        predictions_ref = firebase_service.db.collection('spending_predictions')
        query = predictions_ref.where('user_id', '==', user_id)
        
        if category:
            query = query.where('category', '==', category)
        
        docs = query.stream()
        deleted_count = 0
        
        for doc in docs:
            doc.reference.delete()
            deleted_count += 1
        
        return {
            'user_id': user_id,
            'category': category,
            'deleted_count': deleted_count,
            'message': f"{deleted_count} tahmin kaydı silindi",
            'timestamp': datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Silme hatası: {e}")
        raise HTTPException(status_code=500, detail=f"Kayıtlar silinemedi: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    
    # Development server
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        reload=True,  # Development modunda auto-reload
        log_level="info"
    )
    