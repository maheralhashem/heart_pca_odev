clc;
clear;
close all;
warning('off', 'all');

% 1. Ayarlar ve klasör oluşturma
DATA_PATH = 'heart.csv';
OUTPUT_DIR = 'outputs';
if ~exist(OUTPUT_DIR, 'dir')
    mkdir(OUTPUT_DIR);
end
rng(42);

% 2. Veri yükleme ve temizleme
opts = detectImportOptions(DATA_PATH, 'TreatAsMissing', {'?', 'NA', ' '});
df = readtable(DATA_PATH, opts);

column_names = {'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', ...
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'};
if ~ismember('age', df.Properties.VariableNames) && width(df) == 14
    df.Properties.VariableNames = column_names;
end

if ismember('num', df.Properties.VariableNames)
    df.Properties.VariableNames{'num'} = 'target';
end
df.target = double(df.target > 0);

fprintf('=== 1. VERİ SETİ ÖZETİ (TEMİZLEME ÖNCESİ) ===\n');
fprintf('Toplam Gözlem: %d, Özellik Sayısı: %d\n', height(df), width(df) - 1);

df_clean = rmmissing(df);
fprintf('Temizleme Sonrası Gözlem Sayısı: %d\n', height(df_clean));
fprintf('Sınıf 0 (Sağlıklı): %d | Sınıf 1 (Kalp Hastası): %d\n\n', ...
    sum(df_clean.target == 0), sum(df_clean.target == 1));

feature_names = setdiff(df_clean.Properties.VariableNames, {'target'}, 'stable');
X = table2array(df_clean(:, feature_names));
y = df_clean.target;
num_features = size(X, 2);

% 3. Keşifsel veri analizi (EDA)
eda_stats = table( ...
    mean(X)', std(X)', min(X)', median(X)', max(X)', ...
    'VariableNames', {'Ortalama', 'Std_Sapma', 'Min', 'Medyan', 'Maks'}, ...
    'RowNames', feature_names);
writetable(eda_stats, fullfile(OUTPUT_DIR, 'tablo1_eda_istatistikler.csv'), 'WriteRowNames', true);
disp('=== 2. EDA İSTATİSTİKLERİ (Tablo 1 kaydedildi) ===');
disp(eda_stats);

% Sınıf dağılımı grafiği
fig = figure('Visible', 'off', 'Position', [100, 100, 600, 400]);
counts = [sum(y == 0), sum(y == 1)];
b = bar(counts, 'FaceColor', 'flat');
b.CData(1, :) = [0.23, 0.51, 0.96];
b.CData(2, :) = [0.94, 0.27, 0.27];
set(gca, 'XTickLabel', {'Sağlıklı (0)', 'Kalp Hastası (1)'});
title('Sınıf Dağılımı (Heart Disease Veri Seti)', 'FontWeight', 'bold');
xlabel('Sınıf');
ylabel('Gözlem Sayısı');
text(1:2, counts, num2str(counts'), 'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'bottom', 'FontWeight', 'bold');
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil1_sinif_dagilimi.png'), 'Resolution', 300);
close(fig);

% Pearson korelasyon matrisi
all_names = [feature_names, {'target'}];
all_data = [X, y];
corr_pearson = corr(all_data, 'Type', 'Pearson');

fig = figure('Visible', 'off', 'Position', [100, 100, 900, 750]);
h = heatmap(all_names, all_names, round(corr_pearson, 2));
h.Title = 'Özellikler Arası Pearson Korelasyon Matrisi';
h.Colormap = parula;
caxis([-1, 1]);
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil2_korelasyon_matrisi.png'), 'Resolution', 300);
close(fig);

% 4. Standartlaştırma etkisi (Ham vs Standartlaştırılmış PCA)
[~, ~, ~, ~, explained_raw] = pca(X);
X_std = zscore(X);
[coeff_std, score_std, latent_std, ~, explained_std] = pca(X_std);
cum_evr = cumsum(explained_std);

fprintf('\n=== 3. STANDARTLAŞTIRMA ETKİSİ ===\n');
fprintf('Ham Veri PC1 Açıklanan Varyans: %%%.2f\n', explained_raw(1));
fprintf('Standartlaştırılmış Veri PC1 Açıklanan Varyans: %%%.2f\n', explained_std(1));
fprintf('Özdeğerler: '); fprintf('%.3f ', latent_std); fprintf('\n');
fprintf('Kümülatif Varyans (%%): '); fprintf('%.2f ', cum_evr); fprintf('\n');

% 5. Yamaç grafiği (Scree Plot)
fig = figure('Visible', 'off', 'Position', [100, 100, 950, 500]);
b = bar(1:num_features, explained_std, 'FaceColor', 'flat');
for i = 1:num_features
    if latent_std(i) > 1
        b.CData(i, :) = [0.15, 0.39, 0.92];
    else
        b.CData(i, :) = [0.80, 0.84, 0.88];
    end
end
hold on;
plot(1:num_features, cum_evr, '-o', 'Color', [0.12, 0.16, 0.23], 'LineWidth', 2);
yline(80, '--', 'Color', [0.5, 0.5, 0.5], 'LineWidth', 1);
yline(95, ':', 'Color', [0.4, 0.4, 0.4], 'LineWidth', 1);
hold off;
ylim([0, 108]);
xticks(1:num_features);
xticklabels(compose('PC%d', 1:num_features));
xlabel('Temel Bileşenler');
ylabel('Açıklanan Varyans Oranı (%)');
title({'Yamaç Grafiği (Scree Plot) ve Kümülatif Açıklanan Varyans', ...
       '(Mavi çubuklar: Kaiser Ölçütü \lambda > 1)'}, 'FontWeight', 'bold');
legend({'Açıklanan Varyans (%)', 'Kümülatif Varyans (%)', '%80 Eşiği', '%95 Eşiği'}, ...
       'Location', 'east');
grid on;
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil3_scree_plot.png'), 'Resolution', 300);
close(fig);

% 6. Bileşen yükleri ve 2B izdüşüm
loadings = table(coeff_std(:, 1), coeff_std(:, 2), ...
    'VariableNames', {'PC1', 'PC2'}, 'RowNames', feature_names);
writetable(loadings, fullfile(OUTPUT_DIR, 'tablo2_bilesen_yukleri.csv'), 'WriteRowNames', true);
disp('=== 4. İLK İKİ BİLEŞEN YÜKLERİ (Tablo 2 kaydedildi) ===');
disp(loadings);

fig = figure('Visible', 'off', 'Position', [100, 100, 750, 550]);
hold on;
idx0 = (y == 0);
idx1 = (y == 1);
scatter(score_std(idx0, 1), score_std(idx0, 2), 50, [0.23, 0.51, 0.96], 'filled', 'MarkerFaceAlpha', 0.7);
scatter(score_std(idx1, 1), score_std(idx1, 2), 50, [0.94, 0.27, 0.27], 'filled', 'MarkerFaceAlpha', 0.7);
scatter(mean(score_std(idx0, 1)), mean(score_std(idx0, 2)), 180, [0.23, 0.51, 0.96], 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 2);
scatter(mean(score_std(idx1, 1)), mean(score_std(idx1, 2)), 180, [0.94, 0.27, 0.27], 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 2);
xline(0, 'Color', [0.6, 0.6, 0.6]);
yline(0, 'Color', [0.6, 0.6, 0.6]);
hold off;
xlabel(sprintf('PC1 (Varyansın %%%.1f''i)', explained_std(1)));
ylabel(sprintf('PC2 (Varyansın %%%.1f''i)', explained_std(2)));
title('Standartlaştırılmış Verinin PC1–PC2 Düzlemine İzdüşümü', 'FontWeight', 'bold');
legend({'Sağlıklı (0)', 'Kalp Hastası (1)'}, 'Location', 'best');
grid on;
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil4_pc1_pc2_izdusum.png'), 'Resolution', 300);
close(fig);

% 7. Veri bölme: %70 Eğitim | %15 Doğrulama | %15 Test
cv_test = cvpartition(y, 'HoldOut', 0.15, 'Stratify', true);
X_train_val = X(training(cv_test), :);
y_train_val = y(training(cv_test));
X_test = X(test(cv_test), :);
y_test = y(test(cv_test));

cv_val = cvpartition(y_train_val, 'HoldOut', 0.1765, 'Stratify', true);
X_train = X_train_val(training(cv_val), :);
y_train = y_train_val(training(cv_val));
X_val = X_train_val(test(cv_val), :);
y_val = y_train_val(test(cv_val));

fprintf('\n=== 5. VERİ BÖLÜNME ORANLARI ===\n');
fprintf('Eğitim (Train):   %d örnek (%%%.1f)\n', length(y_train), length(y_train)/length(y)*100);
fprintf('Doğrulama (Val):  %d örnek (%%%.1f)\n', length(y_val), length(y_val)/length(y)*100);
fprintf('Test:             %d örnek (%%%.1f)\n', length(y_test), length(y_test)/length(y)*100);

% 8. 10-Katlı çapraz doğrulama ile bileşen sayısı değerlendirmesi
cv_kfold = cvpartition(y_train_val, 'KFold', 10, 'Stratify', true);
cv_means = zeros(num_features, 1);
cv_stds = zeros(num_features, 1);
val_accs = zeros(num_features, 1);

for k = 1:num_features
    fold_accs = zeros(10, 1);
    for f = 1:10
        tr_idx = training(cv_kfold, f);
        te_idx = test(cv_kfold, f);
        y_pred_f = fit_predict_pca_lr(X_train_val(tr_idx, :), y_train_val(tr_idx), ...
                                      X_train_val(te_idx, :), k, false);
        fold_accs(f) = mean(y_pred_f == y_train_val(te_idx)) * 100;
    end
    cv_means(k) = mean(fold_accs);
    cv_stds(k) = std(fold_accs);

    y_pred_v = fit_predict_pca_lr(X_train, y_train, X_val, k, false);
    val_accs(k) = mean(y_pred_v == y_val) * 100;
end

[max_cv, best_k] = max(cv_means);
fprintf('\nEn İyi Bileşen Sayısı (10-Katlı ÇD): k = %d (Doğruluk: %%%.2f)\n', best_k, max_cv);

% Bileşen sayısına göre başarım grafiği
fig = figure('Visible', 'off', 'Position', [100, 100, 850, 480]);
errorbar(1:num_features, cv_means, cv_stds, '-o', 'Color', [0.12, 0.16, 0.23], 'LineWidth', 1.8);
hold on;
yline(cv_means(end), '--', 'Color', [0.94, 0.27, 0.27], 'LineWidth', 1.5);
scatter(best_k, max_cv, 100, [0.15, 0.39, 0.92], 'filled');
hold off;
xticks(1:num_features);
xlabel('Bileşen Sayısı (k)');
ylabel('Sınıflandırma Doğruluğu (%)');
title('Bileşen Sayısına Göre Lojistik Regresyon Başarımı', 'FontWeight', 'bold');
legend({'10-Katlı ÇD Ortalaması (\pm1 Std)', ...
        sprintf('Tüm Özellikler (k=13): %%%.1f', cv_means(end)), ...
        sprintf('En İyi k=%d (%%%.1f)', best_k, max_cv)}, 'Location', 'southeast');
grid on;
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil5_bilesen_basarimi.png'), 'Resolution', 300);
close(fig);

% 9. Test kümesi değerlendirmesi ve karışıklık matrisleri
evaluate_on_test(X_train_val, y_train_val, X_test, y_test, best_k, ...
    sprintf('PCA (k=%d)', best_k), fullfile(OUTPUT_DIR, 'sekil6_karisiklik_matrisi_pca.png'));
evaluate_on_test(X_train_val, y_train_val, X_test, y_test, num_features, ...
    'Tüm Özellikler (k=13)', fullfile(OUTPUT_DIR, 'sekil7_karisiklik_matrisi_tum.png'));

% 10. Ek analizler (Aykırı değerler, Spearman, EDA grafikleri, Whitening)
z_scores = abs((X - mean(X)) ./ std(X));
outlier_counts = sum(z_scores > 3);
fprintf('\n=== 6. Z-SKORU İLE AYKIRI DEĞER ANALİZİ (|z| > 3) ===\n');
for i = 1:num_features
    if outlier_counts(i) > 0
        fprintf('%s: %d\n', feature_names{i}, outlier_counts(i));
    end
end

% Spearman korelasyon matrisi
corr_spearman = corr(all_data, 'Type', 'Spearman');
fig = figure('Visible', 'off', 'Position', [100, 100, 900, 750]);
h = heatmap(all_names, all_names, round(corr_spearman, 2));
h.Title = 'Özellikler Arası Spearman Korelasyon Matrisi';
h.Colormap = parula;
caxis([-1, 1]);
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil8_spearman_korelasyon.png'), 'Resolution', 300);
close(fig);

% Kutu grafikleri (Box Plot)
cont_features = {'age', 'trestbps', 'chol', 'thalach'};
fig = figure('Visible', 'off', 'Position', [100, 100, 950, 700]);
for i = 1:4
    subplot(2, 2, i);
    boxplot(df_clean.(cont_features{i}), y, 'Labels', {'Sağlıklı (0)', 'Kalp Hastası (1)'});
    title(sprintf('%s — Sınıfa Göre Kutu Grafiği', cont_features{i}), 'FontWeight', 'bold');
end
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil9_kutu_grafikleri.png'), 'Resolution', 300);
close(fig);

% Histogram ve KDE eğrileri
fig = figure('Visible', 'off', 'Position', [100, 100, 950, 700]);
for i = 1:4
    subplot(2, 2, i);
    vals = df_clean.(cont_features{i});
    hold on;
    histogram(vals(y == 0), 'Normalization', 'pdf', 'FaceColor', [0.23, 0.51, 0.96], 'FaceAlpha', 0.45);
    histogram(vals(y == 1), 'Normalization', 'pdf', 'FaceColor', [0.94, 0.27, 0.27], 'FaceAlpha', 0.45);
    [f0, xi0] = ksdensity(vals(y == 0));
    [f1, xi1] = ksdensity(vals(y == 1));
    plot(xi0, f0, 'Color', [0.15, 0.39, 0.92], 'LineWidth', 2);
    plot(xi1, f1, 'Color', [0.85, 0.15, 0.15], 'LineWidth', 2);
    hold off;
    title(sprintf('%s — Histogram ve KDE Eğrisi', cont_features{i}), 'FontWeight', 'bold');
    legend({'Sağlıklı (0)', 'Kalp Hastası (1)'}, 'Location', 'best');
end
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil10_histogram_kde.png'), 'Resolution', 300);
close(fig);

% Paralel koordinatlar grafiği
fig = figure('Visible', 'off', 'Position', [100, 100, 1050, 500]);
group_labels = categorical(y, [0, 1], {'Sağlıklı', 'Kalp Hastası'});
parallelcoords(X_std, 'Group', group_labels, 'Labels', feature_names);
title('Standartlaştırılmış Özellikler için Paralel Koordinatlar Grafiği', 'FontWeight', 'bold');
grid on;
exportgraphics(fig, fullfile(OUTPUT_DIR, 'sekil11_paralel_koordinatlar.png'), 'Resolution', 300);
close(fig);

% PCA Whitening (Sphering) karşılaştırması
whiten_folds = zeros(10, 1);
for f = 1:10
    tr_idx = training(cv_kfold, f);
    te_idx = test(cv_kfold, f);
    y_pred_wf = fit_predict_pca_lr(X_train_val(tr_idx, :), y_train_val(tr_idx), ...
                                   X_train_val(te_idx, :), best_k, true);
    whiten_folds(f) = mean(y_pred_wf == y_train_val(te_idx)) * 100;
end
whiten_cv = mean(whiten_folds);
y_pred_w = fit_predict_pca_lr(X_train_val, y_train_val, X_test, best_k, true);

acc_w = mean(y_pred_w == y_test) * 100;
tp_w = sum((y_test == 1) & (y_pred_w == 1));
fn_w = sum((y_test == 1) & (y_pred_w == 0));
rec_w = tp_w / (tp_w + fn_w) * 100;

fprintf('\n=== 7. PCA WHITENING (SPHERING) KARŞILAŞTIRMASI ===\n');
fprintf('PCA (k=%d, whiten=False) 10-Katlı ÇD: %%%.2f\n', best_k, max_cv);
fprintf('PCA (k=%d, whiten=True)  10-Katlı ÇD: %%%.2f\n', best_k, whiten_cv);
fprintf('PCA Whitening Test Doğruluğu: %%%.2f | Recall: %%%.2f\n', acc_w, rec_w);
fprintf('\nTüm grafikler ve tablolar ''%s/'' klasörüne başarıyla kaydedildi!\n', OUTPUT_DIR);

% --- Yardımcı fonksiyonlar ---

function y_pred = fit_predict_pca_lr(X_tr, y_tr, X_te, k, use_whiten)
    % Eğitim seti üzerinde standartlaştırma ve PCA
    mu = mean(X_tr, 1);
    sigma = std(X_tr, 0, 1);
    sigma(sigma == 0) = 1;

    X_tr_std = (X_tr - mu) ./ sigma;
    X_te_std = (X_te - mu) ./ sigma;

    [coeff, ~, latent] = pca(X_tr_std);
    Z_tr = X_tr_std * coeff(:, 1:k);
    Z_te = X_te_std * coeff(:, 1:k);

    if use_whiten
        scale_w = sqrt(latent(1:k))';
        Z_tr = Z_tr ./ scale_w;
        Z_te = Z_te ./ scale_w;
    end

    mdl = fitclinear(Z_tr, y_tr, 'Learner', 'logistic', 'Regularization', 'ridge');
    y_pred = predict(mdl, Z_te);
end

function evaluate_on_test(X_tr, y_tr, X_te, y_te, k_comp, title_suffix, filepath)
    % Test tahmini ve metrik hesaplama
    y_pred = fit_predict_pca_lr(X_tr, y_tr, X_te, k_comp, false);

    cm = confusionmat(y_te, y_pred);
    tn = cm(1, 1); fp = cm(1, 2);
    fn = cm(2, 1); tp = cm(2, 2);

    acc = (tp + tn) / sum(cm(:)) * 100;
    prec = tp / (tp + fp) * 100;
    rec = tp / (tp + fn) * 100;
    f1 = 2 * (prec * rec) / (prec + rec);

    fprintf('\n--- TEST SONUÇLARI (%s) ---\n', title_suffix);
    fprintf('Accuracy: %%%.2f | Precision: %%%.2f | Recall: %%%.2f | F1-Score: %%%.2f\n', ...
        acc, prec, rec, f1);

    fig = figure('Visible', 'off', 'Position', [100, 100, 520, 440]);
    cc = confusionchart(cm, {'Sağlıklı (0)', 'Kalp Hastası (1)'});
    cc.Title = sprintf('Karışıklık Matrisi — %s (Doğruluk: %%%.1f, Recall: %%%.1f)', ...
        title_suffix, acc, rec);
    cc.XLabel = 'Tahmin Edilen Sınıf';
    cc.YLabel = 'Gerçek Sınıf';
    exportgraphics(fig, filepath, 'Resolution', 300);
    close(fig);
end