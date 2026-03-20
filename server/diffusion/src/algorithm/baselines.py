import pandas as pd
import numpy as np
import torch
from torch import nn
# from torchvision import models, transforms
from scipy.stats import entropy
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.mixture import GaussianMixture
from tqdm import tqdm
from matplotlib import pyplot as plt
import seaborn as sns

class KNNBaseline:
    def __init__(self, n_neighbors, train_data):
        self.imputer = KNNImputer(n_neighbors=n_neighbors)
        self.imputer.fit(train_data)
    
    def infer(self, data):
        filled_data = self.imputer.transform(data)
        return filled_data
        
        
class MeanBaseline:
    def __init__(self, train_data):
        self.imputer = SimpleImputer(strategy='mean')
        self.imputer.fit(train_data)
    
    def fill(self, data : np.ndarray):
        filled_data = self.imputer.transform(data)
        return filled_data
        
        
class RandomForestBaseline:
    def __init__(self, n_estimators, train_data):
        self.n_estimators = n_estimators
        self.imputer = SimpleImputer(strategy='mean', fill_value=0)
        self.imputer.fit(train_data)
        train_fill = self.imputer.transform(train_data)
        self.regressor = RandomForestRegressor(n_estimators=n_estimators, random_state=0)
        self.regressor.fit(train_fill, train_fill) 
        
        if isinstance(train_data, np.ndarray):
            train_set = pd.DataFrame(data=train_data.copy(), columns=np.arange(train_data.shape[1]))
        elif isinstance(train_data, pd.DataFrame):
            train_set = train_data.copy()
            
    def fill(self, data):
        filled_data = pd.DataFrame(data=self.imputer.transform(data), columns=np.arange(data.shape[1]))
        raw_data = pd.DataFrame(data=data, columns=filled_data.columns)
        for i in range(filled_data.shape[1]):
            y = filled_data[raw_data.iloc[:, i].isnull()]
            if not y.empty:
                x = filled_data.loc[y.index, :]
                # filled_data.loc[filled_data.iloc[:,i].isnull(), filled_data.columns[i]] = self.regressors[i].predict(x)
                filled_data.loc[raw_data.iloc[:,i].isnull(), filled_data.columns[i]] = self.regressor.predict(x)[:, i]
        return filled_data.values
    
class GMMBaseline:
    def __init__(self, n_components, train_data, max_epoch):
        np.random.seed(0)
        self.imputer = SimpleImputer(strategy='mean')
        self.train_data = self.imputer.fit_transform(train_data)
        self.gmm = GaussianMixture(n_components=n_components, max_iter=max_epoch)
        self.gmm.fit(self.train_data)
        

    def infer(self, n_samples):
        X_new, _ = self.gmm.sample(n_samples=n_samples)
        return X_new

# from common.visual_utils import plot_heatmaps, plot_distributions

def plot_heatmaps(raw, filled, names=['Raw', 'Filled'], path=''):
    raw_df = raw
    gen_df = filled

    raw_corr = raw_df.corr(min_periods=1)
    gen_corr = gen_df.corr(min_periods=1)
    
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 10))
    fig.suptitle("Correlations")
    
    sns.heatmap(data=raw_corr, ax=axes[0], annot=False, vmin=0, vmax=1)
    axes[0].set_title(names[0])
    sns.heatmap(data=gen_corr, ax=axes[1], annot=False, vmin=0, vmax=1)
    axes[1].set_title(names[1])

    plt.savefig(path)
    plt.close()

def plot_distributions(raw : pd.DataFrame, filled : pd.DataFrame, names=['Raw', 'Filled'], path=''):
    features = sorted(raw.columns.tolist())
    fig, axes = plt.subplots(nrows=len(features), ncols=2, figsize=(12, 6*len(features)))
    if len(features) > 1:
        for idx, feature in enumerate(features):
            axes[idx, 0].set_ylabel(feature)
            
            axes[idx, 0].set_title(names[0])
            axes[idx, 0].hist(raw[feature], bins=20, alpha=0.5, color='blue')

            axes[idx, 1].hist(filled[feature], bins=20, alpha=0.5, color='green')
            axes[idx, 1].set_title("Generated")

    else: 
        feature = features[0]
        axes[0].set_ylabel(feature) 
        
        axes[0].set_title(names[0])
        axes[0].hist(raw[feature], bins=20, alpha=0.5, color='blue')

        axes[1].hist(filled[feature], bins=20, alpha=0.5, color='green')
        axes[1].set_title(names[1])

    # 保存合并后的图像
    plt.subplots_adjust(top=0.95, hspace=0.3)
    plt.savefig(path)
    plt.close()
    
    
class VAEencoder(nn.Module):
    def __init__(self, x_dim, hidden_dim, latent_dim):
        super(VAEencoder, self).__init__()
        self.mu = nn.Sequential(nn.Linear(x_dim, hidden_dim), 
                                nn.ReLU(), 
                                nn.Linear(hidden_dim, latent_dim))
        self.sigma = nn.Sequential(nn.Linear(x_dim, hidden_dim), 
                                   nn.ReLU(), 
                                   nn.Linear(hidden_dim, latent_dim))
    
    def forward(self, xs):
        cur_mu, cur_sigma = self.mu(xs), self.sigma(xs)
        return cur_mu, cur_sigma


class VAEdecoder(nn.Module):
    def __init__(self, x_dim, hidden_dim, latent_dim) -> None:
        super(VAEdecoder, self).__init__()
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), 
                                     nn.ReLU(), 
                                     nn.Linear(hidden_dim, x_dim)) 

    def forward(self, zs):
        return self.decoder(zs)

class VAE(nn.Module):
    def __init__(self, x_dim=1, hidden_dim=128, latent_dim=10):
        super(VAE, self).__init__()
        self.x_dim=x_dim
        self.hidden_dim=hidden_dim
        self.latent_dim=latent_dim
        self.encoder = VAEencoder(x_dim=x_dim, hidden_dim=self.hidden_dim, latent_dim=self.latent_dim)
        self.decoder = VAEdecoder(x_dim=x_dim, hidden_dim=self.hidden_dim, latent_dim=self.latent_dim)

    def forward(self, xs):
        mu, sigma = self.encoder(xs)
        part = torch.exp(sigma / 2)
        sample = torch.randn_like(part)
        sample = (mu + sample * part)
        output = self.decoder(sample)
        return output, mu, sigma
    
class VAELoss(nn.Module):
    def __init__(self):
        super(VAELoss, self).__init__()
        self.kldv = nn.CrossEntropyLoss()
        
    def recon_loss(self, x, x_):
        los = nn.MSELoss(reduction='sum')
        return los(x, x_)

    def forward(self, x, x_, mu, sigma):
        recon = self.recon_loss(x, x_)
        kldv = self.kldv(x, x_)
        return recon + kldv 

class VAEBaseline:
    def __init__(self, train_data, max_epoch, log_path, load_path):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if load_path is None:
            self.VAE = VAE(x_dim=train_data.shape[1]).to(self.device)
        else:
            self.VAE = torch.load(os.path.join(load_path, 'VAE.pt'))
        self.loss_func = VAELoss().to(self.device)
        self.optimizer = torch.optim.Adam(params=self.VAE.parameters(), lr=1e-3)
        self.max_epoch = max_epoch
        self.imputer = SimpleImputer(strategy='mean')
        self.train_set = train_data # for plot
        self.train_data = self.imputer.fit_transform(train_data.values)
        batch_size = 512
        with tqdm(total=max_epoch) as pbar:
            pbar.set_description('Training VAE')
            
            for epoch in range(self.max_epoch):
                for start in range(0, train_data.shape[0], batch_size):
                    data = torch.tensor(self.train_data[start:start+batch_size],dtype=torch.float32).to(self.device)
                    output, mu, sigma = self.VAE(data)
                    loss = self.loss_func(output, data, mu, sigma)
                    
                    self.optimizer.zero_grad()   
                    loss.backward() 
                    self.optimizer.step()  
                
                if (epoch + 1) % 100 == 0:
                    gen_data = pd.DataFrame(data=self.infer(n_samples=2000), columns=self.train_set.columns)
                    plot_heatmaps(raw=self.train_set, filled=gen_data, 
                                  names=['Raw', 'Gen'], 
                                  path=os.path.join(log_path, 'figures', f'VAE[{epoch+1}]-correlations.png')) 
                    plot_distributions(raw=self.train_set, filled=gen_data, 
                                       names=['Raw', 'Gen'], 
                                       path=os.path.join(log_path, 'figures', f'VAE[{epoch+1}]-features.png')) 
                    torch.save(self.VAE, os.path.join(log_path, 'VAE.pt'))
                    
                pbar.update(1)    
                
    def infer(self, n_samples):
        with torch.no_grad():
            latent_vectors = torch.randn(n_samples, self.VAE.latent_dim).to(self.device)
            generated_samples = self.VAE.decoder(latent_vectors)
        ret = generated_samples.cpu().numpy()
        # print(sum(np.isnan(ret)))
        return ret

class GAN(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim):
        super(GAN, self).__init__()
        torch.manual_seed(1)      
        np.random.seed(1)
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        # input_dim为最终random sample的维度，output_dim为原始维度
        self.generator = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.discriminator = nn.Sequential(
            nn.Linear(output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.to(self.device)
        
    def forward(self, x):
        rnd_sample = torch.randn((x.shape[0], self.latent_dim)).to(self.device)
        generated = self.generator(rnd_sample)
        return generated


class GANBaseline:
    def __init__(self, train_data, max_epoch, log_path=None, logger=None):
        self.GAN = GAN(latent_dim=64, 
                       hidden_dim=512,
                       output_dim=train_data.shape[1])
        self.imputer = SimpleImputer(strategy='mean')
        self.train_set = train_data
        self.train_data = self.imputer.fit_transform(train_data.values)
        self.logger=logger
        batch_size = 512
        learning_rate = 1e-4
        g_optimizer = torch.optim.Adam(params=self.GAN.generator.parameters(), lr=learning_rate)
        d_optimizer = torch.optim.Adam(params=self.GAN.discriminator.parameters(), lr=learning_rate)
        g_loss_func = nn.CrossEntropyLoss().to(self.GAN.device)
        with tqdm(total=max_epoch) as pbar:
            pbar.set_description('Training GAN')
            
            for epoch in range(max_epoch):
                for start in range(0, self.train_data.shape[0], batch_size):
                    data = torch.tensor(self.train_data[start:start+batch_size], dtype=torch.float32).to(self.GAN.device)
                    gen = self.GAN(data)
                    real_score = self.GAN.discriminator(data)
                    gen_score = self.GAN.discriminator(gen)
                    
                    # generator_loss = -1/torch.mean(torch.log(1.-gen_score))
                    generator_loss = g_loss_func(data, gen)
                    discriminator_loss = -torch.mean(torch.log(real_score)+torch.log(1-gen_score))
                    
                    g_optimizer.zero_grad()
                    d_optimizer.zero_grad()
                    
                    generator_loss.backward(retain_graph=True)
                    discriminator_loss.backward(retain_graph=True)
                    
                    g_optimizer.step()
                    d_optimizer.step()
                
                if (epoch + 1) % 100 == 0 and log_path is not None:
                    self.logger.add_scalar('discriminator score', gen_score.mean(), epoch+1)
                    self.logger.add_scalar('discriminator loss', discriminator_loss, epoch+1)
                    self.logger.add_scalar('generator loss', generator_loss, epoch+1)
                    gen_data = pd.DataFrame(data=self.infer(n_samples=2000), columns=self.train_set.columns)
                    plot_heatmaps(raw=self.train_set, filled=gen_data, 
                                    names=['Raw', 'Gen'], 
                                    path=os.path.join(log_path, 'figures', f'GAN[{epoch+1}]-correlations.png')) 
                    plot_distributions(raw=self.train_set, filled=gen_data, 
                                        names=['Raw', 'Gen'], 
                                        path=os.path.join(log_path, 'figures', f'GAN[{epoch+1}]-features.png')) 
                    torch.save(self.GAN, os.path.join(log_path, 'GAN.pt'))
                    
                pbar.update(1)

    def infer(self, n_samples):
        with torch.no_grad():
            latent_vectors = torch.randn(n_samples, self.GAN.latent_dim).to(self.GAN.device)
            generated_samples = self.GAN.generator(latent_vectors)
        ret = generated_samples.cpu().numpy()
        return ret
    
import os 
import numpy as np
from skimage.metrics import structural_similarity as ssim
from scipy.special import kl_div
from scipy.spatial.distance import cosine
from scipy.stats import wasserstein_distance, ks_2samp, entropy, kurtosis
from sklearn.preprocessing import MinMaxScaler

class EvaluationMetrics:
    def __init__(self) -> None:
        pass

    def calculate(self, real_data, generate_data, csv_path, cover=False, name=None):
        self.real, self.gen = real_data, generate_data
        # self.real, self.gen =  MinMaxScaler().fit_transform(real_data),  MinMaxScaler().fit_transform(generate_data)
        newline = {'Name':name}
        
        # 相似性指标
        # newline['EMD distance'] = np.mean([wasserstein_distance(self.real[:, i], self.gen[:, i]) for i in range(real_data.shape[1])])
        newline['KS statistic'], newline['KS p-value'] = ks_2samp(self.real.reshape(-1), self.gen.reshape(-1))
        # newline['SSIM'] = np.mean([ssim(real_data[:, i], generate_data[:, i], data_range=1.0) for i in range(real_data.shape[1])])
        newline['cos similarity'] = np.mean([1 - cosine(self.real[:, i], self.gen[:, i]) for i in range(self.real.shape[1])])

        # 多样性指标
        newline['Simpson diversity'] = np.sum(np.square(self.gen / np.sum(self.gen)))
        newline['Kurtosis'] = np.mean(kurtosis(self.gen))
        newline['shannon diveristy'] = np.mean([self.sample_diversity(generate_data[:, i]) for i in range(generate_data.shape[1])])

        if (not cover) and os.path.exists(csv_path) and os.path.isfile(csv_path):
            df = pd.read_csv(csv_path, index_col=None)
            df = pd.concat([df, pd.DataFrame([newline]).reindex(columns=df.columns)], axis=0)
        else:
            df = pd.DataFrame([newline])
        df.to_csv(csv_path, index=None)
        return df
        
    def sample_diversity(self, samples):
        return entropy(np.histogram(samples, bins='auto')[0])
    
    def shannon_diversity(self, data):
        total_sum = np.sum(data)
        proportions = data / total_sum
        shannon_index = -np.sum(proportions * np.log(proportions))
        return shannon_index
    

if __name__ == '__main__':
    # train_data = np.array([[1,2,3], [4,np.nan,6], [np.nan,6,7]])
    train_data = np.random.randn(1000,48)
    # train_data = pd.read_csv('../../data/datasets/pksim_5000.csv', index_col=None).values
    # data = np.array([[1, 2, np.nan],
    #                 [4, np.nan, 6],
    #                 [7, 8, 9]])
    # imputer = MeanBaseline(train_data=train)
    imputer = KNNBaseline(n_neighbors=21, train_data=train_data)
    # imputer = RandomForestBaseline(n_estimators=100, train_data=train)
    train_data = imputer.infer(train_data)
    # print(np.sum(np.isnan(train_data))) 
    # gens = [VAEBaseline(train_data=train_data, max_epoch=10**i).infer(n_samples=train_data.shape[0]) for i in range(1, 3)]
    # generator = GMMBaseline(n_components=2, train_data=train_data)
    # gen0 = generator.infer(n_samples=train_data.shape[0])
    evals = EvaluationMetrics()
    # evals.calculate(real_data=train_data, generate_data=gen0, csv_path='test.csv', cover=True, name='GMM')
    # for i in range(len(gens)):
    #     evals.calculate(real_data=train_data, generate_data=gens[i], csv_path='test.csv', cover=False, name='VAE'+str(i+1))
        
    generator = GANBaseline(train_data=train_data, max_epoch=10)
    gen_data = generator.infer(n_samples=1000)
    evals.calculate(real_data=train_data, generate_data=gen_data, csv_path='test.csv', cover=True, name='GAN')
    

        