import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
from models.build import build_model
from config import get_config
from data.build import build_dataset, build_transform
from torch.utils.data import DataLoader
import cv2
from tqdm import tqdm

class ModelVisualizer:
    def __init__(self, model_path, config):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = config
        self.model = build_model(config)
        self.load_checkpoint(model_path)
        self.model.eval()
        self.model.to(self.device)
        
        # Create output directory for visualizations
        self.output_dir = 'visualization_results'
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Class names mapping
        self.class_names = ['Boneanomaly', 'Fracture', 'Softtissue']
        
        # Set plotting style
        plt.rcParams.update({
            'font.family': 'Courier New',  # monospace font
            'font.size': 20,
            'axes.titlesize': 20,
            'axes.labelsize': 20,
            'xtick.labelsize': 20,
            'ytick.labelsize': 20,
            'legend.fontsize': 20,
            'figure.titlesize': 20
        })
        
        # Color scheme
        self.colors = ['#9671bd', '#77b5b6', '#7e7e7e']  # Main colors
        self.edge_colors = ['#6a408d', '#378d94', '#4e4e4e']  # Edge colors
        self.line_color = '#8a8a8a'  # Neutral grey for lines
        
    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if 'model' in checkpoint:
            self.model.load_state_dict(checkpoint['model'])
        else:
            self.model.load_state_dict(checkpoint)
            
    def get_predictions(self, data_loader):
        all_preds = []
        all_labels = []
        all_confidences = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Getting predictions"):
                if self.config.DATA.ADD_META:
                    images, labels, meta = batch
                    meta = [m.float() for m in meta]
                    meta = torch.stack(meta, dim=0).to(self.device)
                    outputs = self.model(images.to(self.device), meta)
                else:
                    images, labels = batch
                    outputs = self.model(images.to(self.device))
                
                confidences, predictions = torch.max(torch.softmax(outputs, dim=1), dim=1)
                all_preds.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())
                
        return np.array(all_preds), np.array(all_labels), np.array(all_confidences)
    
    def plot_confusion_matrix(self, data_loader):
        """Generate and save confusion matrix"""
        predictions, labels, _ = self.get_predictions(data_loader)
        cm = confusion_matrix(labels, predictions)
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Create custom colormap from our color scheme
        custom_cmap = sns.color_palette([self.colors[0], self.colors[1], self.colors[2]], as_cmap=True)
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap=custom_cmap,
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   square=True,
                   cbar_kws={'shrink': .8},
                   ax=ax)
        
        # Customize the plot
        ax.set_title('Confusion Matrix', pad=20)
        ax.set_xlabel('Predicted', labelpad=10)
        ax.set_ylabel('True', labelpad=10)
        
        # Add grid
        ax.grid(False)  # Remove default grid
        
        # Set aspect ratio to equal
        ax.set_aspect('equal', adjustable='box')
        
        # Save in multiple formats
        plt.savefig(os.path.join(self.output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'confusion_matrix.pdf'), bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'confusion_matrix.svg'), bbox_inches='tight')
        plt.close()
        
    def plot_roc_curves(self, data_loader):
        """Generate and save ROC curves"""
        with torch.no_grad():
            all_labels = []
            all_scores = []
            
            for batch in tqdm(data_loader, desc="Computing ROC curves"):
                if self.config.DATA.ADD_META:
                    images, labels, meta = batch
                    meta = [m.float() for m in meta]
                    meta = torch.stack(meta, dim=0).to(self.device)
                    outputs = self.model(images.to(self.device), meta)
                else:
                    images, labels = batch
                    outputs = self.model(images.to(self.device))
                
                scores = torch.softmax(outputs, dim=1)
                all_labels.extend(labels.cpu().numpy())
                all_scores.extend(scores.cpu().numpy())
            
            all_labels = np.array(all_labels)
            all_scores = np.array(all_scores)
            
            fig, ax = plt.subplots(figsize=(10, 10))
            
            # Plot ROC curves
            for i in range(self.config.MODEL.NUM_CLASSES):
                fpr, tpr, _ = roc_curve(all_labels == i, all_scores[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, 
                       label=f'{self.class_names[i]} (AUC = {roc_auc:.2f})',
                       color=self.colors[i],
                       linewidth=2.6,
                       zorder=3)
            
            # Plot diagonal line
            ax.plot([0, 1], [0, 1], '--', 
                   color=self.line_color,
                   linewidth=2.0,
                   zorder=2)
            
            # Customize the plot
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate', labelpad=10)
            ax.set_ylabel('True Positive Rate', labelpad=10)
            ax.set_title('ROC Curves (Vision + Meta)', pad=20)
            
            # Add grid
            ax.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25)
            ax.grid(True, which='minor', linestyle='-', linewidth=0.25, alpha=0.15)
            ax.set_axisbelow(True)
            
            # Customize legend
            ax.legend(
                loc='lower right',
                frameon=False,
                bbox_to_anchor=(0.95, 0.05)
            )
            
            # Set aspect ratio
            ax.set_aspect('equal', adjustable='box')
            
            # Save in multiple formats
            plt.savefig(os.path.join(self.output_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, 'roc_curves.pdf'), bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, 'roc_curves.svg'), bbox_inches='tight')
            plt.close()
            
    def plot_per_class_accuracy(self, data_loader):
        """Generate and save per-class accuracy bar chart"""
        predictions, labels, _ = self.get_predictions(data_loader)
        
        class_correct = np.zeros(self.config.MODEL.NUM_CLASSES)
        class_total = np.zeros(self.config.MODEL.NUM_CLASSES)
        
        for pred, label in zip(predictions, labels):
            class_total[label] += 1
            if pred == label:
                class_correct[label] += 1
                
        class_accuracy = class_correct / class_total
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create bars
        bars = ax.bar(
            np.arange(len(self.class_names)),
            class_accuracy,
            color=self.colors,
            edgecolor=self.edge_colors,
            linewidth=1.5,
            zorder=3
        )
        
        # Customize the plot
        ax.set_title('Per-class Accuracy', pad=20)
        ax.set_xlabel('Class', labelpad=10)
        ax.set_ylabel('Accuracy', labelpad=10)
        
        # Set x-ticks
        ax.set_xticks(np.arange(len(self.class_names)))
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2%}',
                   ha='center', va='bottom')
        
        # Add grid
        ax.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25, axis='y')
        ax.set_axisbelow(True)
        
        # Set y-axis limits with some padding
        ax.set_ylim(0, max(class_accuracy) * 1.15)
        
        # Save in multiple formats
        plt.savefig(os.path.join(self.output_dir, 'per_class_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'per_class_accuracy.pdf'), bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'per_class_accuracy.svg'), bbox_inches='tight')
        plt.close()
        
    def visualize_feature_maps(self, data_loader):
        """Visualize feature maps from different stages"""
        def hook_fn(module, input, output):
            self.feature_maps.append(output)
            
        # Register hooks for different stages
        hooks = []
        self.feature_maps = []
        
        # Add hooks to the stages we want to visualize
        hooks.append(self.model.stage_1[-1].register_forward_hook(hook_fn))
        hooks.append(self.model.stage_2[-1].register_forward_hook(hook_fn))
        hooks.append(self.model.stage_3[-1].register_forward_hook(hook_fn))
        hooks.append(self.model.stage_4[-1].register_forward_hook(hook_fn))
        
        # Get a batch of images
        batch = next(iter(data_loader))
        if self.config.DATA.ADD_META:
            images, _, meta = batch
            meta = [m.float() for m in meta]
            meta = torch.stack(meta, dim=0).to(self.device)
            _ = self.model(images.to(self.device), meta)
        else:
            images, _ = batch
            _ = self.model(images.to(self.device))
            
        # Create visualizations
        for idx, feature_map in enumerate(self.feature_maps):
            if isinstance(feature_map, tuple):  # Some layers might return multiple outputs
                feature_map = feature_map[0]
            
            # Take the first image's feature maps
            feature_map = feature_map[0].detach().cpu()
            
            # If the feature map includes attention tokens, remove them
            if len(feature_map.shape) == 2:  # For attention layers
                continue
                
            # Normalize feature maps
            feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min())
            
            # Plot first 16 channels or all if less than 16
            num_channels = min(16, feature_map.shape[0])
            fig, axes = plt.subplots(4, 4, figsize=(12, 12))
            for i in range(num_channels):
                ax = axes[i//4, i%4]
                ax.imshow(feature_map[i], cmap='viridis')
                ax.axis('off')
            
            plt.suptitle(f'Feature Maps - Stage {idx+1}')
            plt.savefig(os.path.join(self.output_dir, f'feature_maps_stage_{idx+1}.png'))
            plt.close()
            
        # Remove hooks
        for hook in hooks:
            hook.remove()
            
    def visualize_attention_maps(self, data_loader):
        """Visualize attention maps from MHSA blocks"""
        def attention_hook(module, input, output):
            self.attention_maps.append(output)
            
        # Register hooks for MHSA blocks
        hooks = []
        self.attention_maps = []
        
        # Add hooks to the MHSA blocks
        for block in self.model.stage_3:
            if hasattr(block, 'attn'):
                hooks.append(block.attn.register_forward_hook(attention_hook))
        for block in self.model.stage_4:
            if hasattr(block, 'attn'):
                hooks.append(block.attn.register_forward_hook(attention_hook))
                
        # Get a batch of images
        batch = next(iter(data_loader))
        if self.config.DATA.ADD_META:
            images, _, meta = batch
            meta = [m.float() for m in meta]
            meta = torch.stack(meta, dim=0).to(self.device)
            _ = self.model(images.to(self.device), meta)
        else:
            images, _ = batch
            _ = self.model(images.to(self.device))
            
        # Visualize attention maps
        for idx, attn_map in enumerate(self.attention_maps):
            if isinstance(attn_map, tuple):
                attn_map = attn_map[0]
                
            # Take the first image's attention maps
            attn_map = attn_map[0].detach().cpu()
            
            # Average attention weights across heads
            attn_map = attn_map.mean(dim=0)
            
            # Reshape if necessary
            if len(attn_map.shape) == 1:
                attn_map = attn_map.reshape(-1, 1)
            
            fig, ax = plt.subplots(figsize=(10, 10))
            
            # Create heatmap
            sns.heatmap(
                attn_map,
                cmap='viridis',
                xticklabels=False,
                yticklabels=False,
                square=True,
                cbar_kws={'shrink': .8},
                ax=ax
            )
            
            # Customize the plot
            ax.set_title(f'Attention Map {idx+1}', pad=20)
            
            # Set aspect ratio
            ax.set_aspect('equal', adjustable='box')
            
            # Save in multiple formats
            plt.savefig(os.path.join(self.output_dir, f'attention_map_{idx+1}.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, f'attention_map_{idx+1}.pdf'), bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, f'attention_map_{idx+1}.svg'), bbox_inches='tight')
            plt.close()
            
        # Remove hooks
        for hook in hooks:
            hook.remove()
            
    def analyze_misclassifications(self, data_loader):
        """Analyze and visualize misclassified samples"""
        predictions, labels, confidences = self.get_predictions(data_loader)
        
        # Find misclassified samples
        misclassified = predictions != labels
        misclassified_indices = np.where(misclassified)[0]
        
        # Plot confidence distribution for correct vs incorrect predictions
        plt.figure(figsize=(10, 6))
        plt.hist(confidences[~misclassified], bins=50, alpha=0.5, label='Correct', density=True)
        plt.hist(confidences[misclassified], bins=50, alpha=0.5, label='Incorrect', density=True)
        plt.xlabel('Confidence')
        plt.ylabel('Density')
        plt.title('Confidence Distribution: Correct vs Incorrect Predictions')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'confidence_distribution.png'))
        plt.close()
        
        # Create confusion pairs analysis
        misclassified_true = labels[misclassified]
        misclassified_pred = predictions[misclassified]
        confusion_pairs = np.array(list(zip(misclassified_true, misclassified_pred)))
        
        # Count frequency of each confusion pair
        unique_pairs, counts = np.unique(confusion_pairs, axis=0, return_counts=True)
        sorted_indices = np.argsort(-counts)
        top_k = min(10, len(counts))
        
        plt.figure(figsize=(12, 6))
        for i in range(top_k):
            idx = sorted_indices[i]
            pair = unique_pairs[idx]
            true_class = self.class_names[pair[0]]
            pred_class = self.class_names[pair[1]]
            plt.bar(f"{true_class}->{pred_class}", counts[idx])
        plt.xticks(rotation=45)
        plt.title('Top Confusion Pairs')
        plt.xlabel('True->Predicted')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'confusion_pairs.png'))
        plt.close()

def parse_args():
    parser = argparse.ArgumentParser(description='Visualization script')
    parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file')
    parser.add_argument('--model-path', type=str, required=True, help='path to model checkpoint')
    parser.add_argument('--data-path', type=str, required=True, help='path to dataset')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size for visualization')
    parser.add_argument('--zip', action='store_true', help='use zipped dataset')
    parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                        help='no: no cache, full: cache all data, part: sharding the dataset into nonoverlapping pieces')
    parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                        help='mixed precision opt level, if O0, no amp is used')
    parser.add_argument('--output', default='output', type=str, help='output directory')
    parser.add_argument('--accumulation-steps', type=int, help='gradient accumulation steps')
    parser.add_argument('--use-checkpoint', action='store_true',
                        help="whether to use gradient checkpointing to save memory")
    parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument('--throughput', action='store_true', help='Test throughput only')
    parser.add_argument('--local_rank', type=int, required=False, default=0)
    parser.add_argument('--num_workers', type=int, default=8, help='number of data loading workers')
    parser.add_argument('--pin-mem', action='store_true', help='Pin CPU memory in DataLoader')
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem', help='')
    parser.set_defaults(pin_mem=True)
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--device', default='cuda', help='device to use for training / testing')
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', action='store_true', help='Use multi-processing distributed training')
    
    # Model parameters
    parser.add_argument('--pretrain', type=str, help='pretrained model path')
    parser.add_argument('--pretrained', action='store_true', help='use pretrained model')
    parser.add_argument('--resume', type=str, help='resume from checkpoint')
    parser.add_argument('--auto_resume', action='store_true', help='auto resume from checkpoint')
    parser.add_argument('--save_ckpt', action='store_true', help='save checkpoint')
    parser.add_argument('--save_ckpt_freq', type=int, default=1, help='save checkpoint frequency')
    parser.add_argument('--save_ckpt_num', type=int, default=3, help='number of checkpoints to keep')
    parser.add_argument('--start_epoch', type=int, help='start epoch')
    parser.add_argument('--eval', action='store_true', help='evaluate model')
    parser.add_argument('--model_key', type=str, default='model|module', help='which key to load from checkpoint')
    parser.add_argument('--model_prefix', type=str, help='model prefix')
    
    # Dataset parameters
    parser.add_argument('--dataset', type=str, help='dataset name')
    parser.add_argument('--nb_classes', type=int, help='number of classes')
    parser.add_argument('--input_size', type=int, help='image input size')
    parser.add_argument('--data_root', type=str, help='path to dataset root')
    parser.add_argument('--meta_file', type=str, help='path to meta file')
    parser.add_argument('--add_meta', action='store_true', help='add meta information')
    parser.add_argument('--mask_meta', action='store_true', help='mask meta information')
    parser.add_argument('--mask_type', type=str, help='type of meta masking')
    parser.add_argument('--mask_prob', type=float, help='probability of meta masking')
    
    # Training parameters
    parser.add_argument('--lr', type=float, help='learning rate')
    parser.add_argument('--min-lr', type=float, help='lower lr bound for cyclic schedulers')
    parser.add_argument('--warmup-lr', type=float, help='warmup learning rate')
    parser.add_argument('--warmup-epochs', type=int, help='epochs to warmup LR')
    parser.add_argument('--epochs', type=int, help='number of epochs to train')
    parser.add_argument('--start-epoch', type=int, help='manual epoch number (useful on restarts)')
    parser.add_argument('--decay-epochs', type=int, help='epoch interval to decay LR')
    parser.add_argument('--warmup-prefix', action='store_true', help='Warmup iterations before epochs')
    parser.add_argument('--decay-rate', type=float, help='LR decay rate')
    parser.add_argument('--weight-decay', type=float, help='weight decay')
    parser.add_argument('--drop', type=float, help='Dropout rate')
    parser.add_argument('--drop-path', type=float, help='Drop path rate')
    parser.add_argument('--model-ema', action='store_true', help='Enable tracking moving average of model weights')
    parser.add_argument('--model-ema-decay', type=float, help='decay factor for model weights moving average')
    parser.add_argument('--model-ema-force-cpu', action='store_true', help='Force model EMA to be tracked on CPU')
    parser.add_argument('--repeated-aug', action='store_true', help='Use repeated augmentation')
    parser.add_argument('--sync-bn', action='store_true', help='Enable NVIDIA Apex or Torch synchronized BatchNorm')
    parser.add_argument('--optimizer', type=str, help='Optimizer (default: "adamw")')
    parser.add_argument('--opt-eps', type=float, help='Optimizer Epsilon')
    parser.add_argument('--opt-betas', type=float, nargs='+', help='Optimizer Betas')
    parser.add_argument('--clip-grad', type=float, help='Clip gradient norm')
    parser.add_argument('--momentum', type=float, help='SGD momentum')
    parser.add_argument('--sched', type=str, help='LR scheduler')
    parser.add_argument('--lr_scheduler_name', type=str, help='Name of learning rate scheduler')
    parser.add_argument('--lr_scheduler_decay_epochs', type=int, help='Decay epochs for lr scheduler')
    parser.add_argument('--lr_scheduler_decay_rate', type=float, help='Decay rate for lr scheduler')
    parser.add_argument('--lr_scheduler_warmup_epochs', type=int, help='Warmup epochs for lr scheduler')
    parser.add_argument('--lr_scheduler_warmup_lr', type=float, help='Warmup learning rate for scheduler')
    parser.add_argument('--lr_scheduler_min_lr', type=float, help='Minimum learning rate for scheduler')
    
    parser.add_argument('--opts', help="Modify config options by adding 'KEY VALUE' pairs", 
                        default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    return args

def build_loader_vis(config):
    """Non-distributed version of build_loader for visualization"""
    config.defrost()
    dataset_train, config.MODEL.NUM_CLASSES = build_dataset(is_train=True, config=config)
    config.freeze()
    print("Successfully built train dataset")
    dataset_val, _ = build_dataset(is_train=False, config=config)
    print("Successfully built val dataset")

    data_loader_train = DataLoader(
        dataset_train,
        batch_size=config.DATA.BATCH_SIZE,
        shuffle=True,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=True,
    )

    data_loader_val = DataLoader(
        dataset_val,
        batch_size=config.DATA.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=False
    )

    return dataset_train, dataset_val, data_loader_train, data_loader_val, None

def main():
    args = parse_args()
    
    # Initialize config
    config = get_config(args)
    config.defrost()
    config.LOCAL_RANK = -1  # Disable distributed training
    config.TRAIN.USE_DDP = False
    config.TEST.SHUFFLE = False
    config.freeze()
    
    # Set random seed
    seed = config.SEED
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Build data loader using non-distributed version
    _, dataset_val, _, data_loader_val, _ = build_loader_vis(config)
    
    # Initialize visualizer
    visualizer = ModelVisualizer(args.model_path, config)
    
    # Generate all visualizations
    print("Generating confusion matrix...")
    visualizer.plot_confusion_matrix(data_loader_val)
    
    print("Generating ROC curves...")
    visualizer.plot_roc_curves(data_loader_val)
    
    print("Generating per-class accuracy chart...")
    visualizer.plot_per_class_accuracy(data_loader_val)
    
    print("Generating feature map visualizations...")
    visualizer.visualize_feature_maps(data_loader_val)
    
    print("Generating attention map visualizations...")
    visualizer.visualize_attention_maps(data_loader_val)
    
    print("Analyzing misclassifications...")
    visualizer.analyze_misclassifications(data_loader_val)
    
    print(f"All visualizations have been saved to the '{visualizer.output_dir}' directory.")

if __name__ == '__main__':
    main()
