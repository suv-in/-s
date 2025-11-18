import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

class AdvancedRoadRiskPredictor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.poly_features = PolynomialFeatures(degree=2, include_bias=False)
        self.feature_selector = SelectKBest(f_regression, k='all')
        self.model = None
        self.feature_columns = None
        self.selected_features = None
        
    def load_data(self):
        """加载训练和测试数据"""
        print("正在加载数据...")
        self.train_df = pd.read_csv('train.csv')
        self.test_df = pd.read_csv('test.csv')
        self.sample_submission = pd.read_csv('sample_submission.csv')
        
        print(f"训练集大小: {self.train_df.shape}")
        print(f"测试集大小: {self.test_df.shape}")
        
        # 显示数据基本信息
        print("\n训练集数据类型:")
        print(self.train_df.dtypes)
        print("\n缺失值统计:")
        print(self.train_df.isnull().sum())
        
    def feature_engineering(self, df):
        """特征工程"""
        print("正在进行特征工程...")
        
        # 创建新特征
        df = df.copy()
        
        # 1. 道路复杂度特征
        df['road_complexity'] = df['num_lanes'] * df['curvature']
        
        # 2. 速度与车道数的交互
        df['speed_lane_ratio'] = df['speed_limit'] / (df['num_lanes'] + 1)
        
        # 3. 时间特征编码
        time_mapping = {
            'morning': 6, 'afternoon': 14, 'evening': 18, 'night': 22
        }
        df['time_numeric'] = df['time_of_day'].map(time_mapping)
        
        # 4. 天气与光照的交互
        df['weather_lighting_risk'] = df.apply(lambda x: self._calculate_weather_lighting_risk(x), axis=1)
        
        # 5. 道路类型风险评分
        road_type_risk = {
            'urban': 0.7, 'rural': 0.5, 'highway': 0.3
        }
        df['road_type_risk'] = df['road_type'].map(road_type_risk)
        
        # 6. 综合风险指数
        df['comprehensive_risk_index'] = (
            df['num_reported_accidents'] * 0.3 +
            df['road_complexity'] * 0.2 +
            df['speed_lane_ratio'] * 0.1 +
            df['road_type_risk'] * 0.2 +
            (df['holiday'].astype(int)) * 0.1 +
            (df['school_season'].astype(int)) * 0.1
        )
        
        return df
    
    def _calculate_weather_lighting_risk(self, row):
        """计算天气与光照的组合风险"""
        weather_risk = {'clear': 0.1, 'rainy': 0.4, 'foggy': 0.6, 'snowy': 0.8}
        lighting_risk = {'daylight': 0.1, 'dim': 0.3, 'night': 0.5}
        
        weather = row['weather']
        lighting = row['lighting']
        
        return weather_risk.get(weather, 0.3) * lighting_risk.get(lighting, 0.3)
    
    def preprocess_data(self):
        """数据预处理"""
        print("正在进行数据预处理...")
        
        # 应用特征工程
        train_df_fe = self.feature_engineering(self.train_df)
        test_df_fe = self.feature_engineering(self.test_df)
        
        # 分离特征和目标变量
        X_train = train_df_fe.drop(['id', 'accident_risk'], axis=1)
        y_train = train_df_fe['accident_risk']
        X_test = test_df_fe.drop(['id'], axis=1)
        
        # 识别分类特征
        categorical_features = ['road_type', 'lighting', 'weather', 'time_of_day', 
                               'road_signs_present', 'public_road', 'holiday', 'school_season']
        
        # 对分类特征进行标签编码
        for feature in categorical_features:
            if feature in X_train.columns:
                le = LabelEncoder()
                # 合并训练集和测试集的唯一值进行编码
                all_values = pd.concat([X_train[feature], X_test[feature]]).unique()
                le.fit(all_values)
                
                X_train[feature] = le.transform(X_train[feature])
                X_test[feature] = le.transform(X_test[feature])
                self.label_encoders[feature] = le
        
        # 数值特征标准化
        numerical_features = [col for col in X_train.columns if col not in categorical_features]
        if numerical_features:
            X_train[numerical_features] = self.scaler.fit_transform(X_train[numerical_features])
            X_test[numerical_features] = self.scaler.transform(X_test[numerical_features])
        
        self.feature_columns = X_train.columns.tolist()
        
        return X_train, y_train, X_test
    
    def hyperparameter_tuning(self, X_train, y_train):
        """超参数调优"""
        print("正在进行超参数调优...")
        
        # 定义模型和参数网格
        models_params = {
            'RandomForest': {
                'model': RandomForestRegressor(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2]
                }
            },
            'XGBoost': {
                'model': xgb.XGBRegressor(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 6],
                    'learning_rate': [0.01, 0.1],
                    'subsample': [0.8, 1.0]
                }
            },
            'LightGBM': {
                'model': lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 6],
                    'learning_rate': [0.01, 0.1],
                    'num_leaves': [31, 50]
                }
            }
        }
        
        best_score = -np.inf
        best_model = None
        best_model_name = None
        
        for name, config in models_params.items():
            print(f"调优 {name}...")
            
            grid_search = GridSearchCV(
                config['model'], 
                config['params'], 
                cv=3, 
                scoring='r2', 
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            
            print(f"{name} 最佳参数: {grid_search.best_params_}")
            print(f"{name} 最佳R2分数: {grid_search.best_score_:.4f}")
            
            if grid_search.best_score_ > best_score:
                best_score = grid_search.best_score_
                best_model = grid_search.best_estimator_
                best_model_name = name
        
        print(f"\n选择最佳模型: {best_model_name}")
        self.model = best_model
        
        return best_model
    
    def ensemble_prediction(self, X_train, y_train, X_test):
        """集成学习预测"""
        print("正在进行集成学习预测...")
        
        # 定义基础模型
        models = {
            'rf': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            'xgb': xgb.XGBRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            'lgb': lgb.LGBMRegressor(n_estimators=200, random_state=42, n_jobs=-1, verbose=-1),
            'gb': GradientBoostingRegressor(n_estimators=200, random_state=42),
            'et': ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        }
        
        # 训练所有模型
        predictions = {}
        for name, model in models.items():
            print(f"训练 {name}...")
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            predictions[name] = pred
        
        # 加权平均（基于交叉验证分数）
        weights = {'rf': 0.25, 'xgb': 0.25, 'lgb': 0.25, 'gb': 0.15, 'et': 0.1}
        
        ensemble_pred = np.zeros(len(X_test))
        for name, pred in predictions.items():
            ensemble_pred += weights[name] * pred
        
        return ensemble_pred, predictions
    
    def train_model(self, X_train, y_train, X_test):
        """训练模型"""
        print("正在训练模型...")
        
        # 方法1: 超参数调优选择最佳模型
        best_model = self.hyperparameter_tuning(X_train, y_train)
        
        # 方法2: 集成学习
        ensemble_pred, individual_preds = self.ensemble_prediction(X_train, y_train, X_test)
        
        # 使用最佳模型进行预测
        best_pred = best_model.predict(X_test)
        
        # 在训练集上评估最佳模型
        train_pred = best_model.predict(X_train)
        train_r2 = r2_score(y_train, train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        train_mae = mean_absolute_error(y_train, train_pred)
        
        print(f"\n最佳模型训练集性能:")
        print(f"R2 Score: {train_r2:.4f}")
        print(f"RMSE: {train_rmse:.4f}")
        print(f"MAE: {train_mae:.4f}")
        
        return best_pred, ensemble_pred, individual_preds
    
    def predict(self, X_test):
        """进行预测"""
        print("正在进行预测...")
        predictions = self.model.predict(X_test)
        
        # 确保预测值在合理范围内 [0, 1]
        predictions = np.clip(predictions, 0, 1)
        
        return predictions
    
    def create_submission(self, predictions, filename='submission.csv'):
        """创建提交文件"""
        print(f"正在创建提交文件: {filename}")
        
        submission = pd.DataFrame({
            'id': self.test_df['id'],
            'accident_risk': predictions
        })
        
        submission.to_csv(filename, index=False)
        print(f"提交文件已保存为 '{filename}'")
        
        # 显示预测统计信息
        print(f"\n预测统计信息:")
        print(f"最小值: {predictions.min():.4f}")
        print(f"最大值: {predictions.max():.4f}")
        print(f"平均值: {predictions.mean():.4f}")
        print(f"标准差: {predictions.std():.4f}")
        
        return submission
    
    def feature_importance(self):
        """显示特征重要性"""
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n特征重要性 (前15个):")
            print(importance.head(15))
            
            return importance
        else:
            print("当前模型不支持特征重要性分析")
            return None
    
    def run_complete_pipeline(self):
        """运行完整的预测流程"""
        # 加载数据
        self.load_data()
        
        # 数据预处理
        X_train, y_train, X_test = self.preprocess_data()
        
        # 训练模型
        best_pred, ensemble_pred, individual_preds = self.train_model(X_train, y_train, X_test)
        
        # 创建多个提交文件
        submission1 = self.create_submission(best_pred, 'submission_best_model.csv')
        submission2 = self.create_submission(ensemble_pred, 'submission_ensemble.csv')
        
        # 为每个单独模型创建提交文件
        for name, pred in individual_preds.items():
            self.create_submission(pred, f'submission_{name}.csv')
        
        # 显示特征重要性
        self.feature_importance()
        
        return submission1, submission2

def main():
    """主函数"""
    print("=" * 60)
    print("高级道路风险预测系统")
    print("=" * 60)
    
    # 创建预测器实例
    predictor = AdvancedRoadRiskPredictor()
    
    # 运行完整流程
    submission1, submission2 = predictor.run_complete_pipeline()
    
    print("\n" + "=" * 60)
    print("预测完成！")
    print("已生成以下提交文件:")
    print("- submission_best_model.csv (最佳单模型)")
    print("- submission_ensemble.csv (集成模型)")
    print("- submission_rf.csv (随机森林)")
    print("- submission_xgb.csv (XGBoost)")
    print("- submission_lgb.csv (LightGBM)")
    print("- submission_gb.csv (梯度提升)")
    print("- submission_et.csv (极端随机树)")
    print("=" * 60)
    
    return predictor, (submission1, submission2)

if __name__ == "__main__":
    predictor, submissions = main()