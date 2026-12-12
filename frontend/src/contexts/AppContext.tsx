import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'

export type Theme = 'light' | 'dark'
export type Language = 'fr' | 'en'

type ContextValue = {
  theme: Theme; language: Language
  setTheme: (theme: Theme) => void; setLanguage: (language: Language) => void
  t: (key: keyof typeof translations.fr) => string
}

export const translations = {
  fr: {
    dashboard:'Tableau de bord', detection:'Détection', federated:'Apprentissage fédéré', monitoring:'Monitoring', experiments:'Expériences', about:'À propos', cnnArchitecture:'Architecture CNN', clients:'Clients', datasets:'Datasets', runs:'Runs', models:'Modèles', management:'Gestion',
    overview:'Vue d’ensemble', backend:'Backend', model:'Modèle global', classes:'Classes', imageSize:'Taille d’image', simulatedClients:'Clients simulés', rounds:'Rounds',
    online:'En ligne', offline:'Hors ligne', unknown:'Inconnu', notVerified:'Non vérifié', modelLoaded:'Modèle chargé', modelMissing:'Modèle absent',
    apiMode:'Mode API / Backend', localMode:'Inférence locale', localUnavailable:'Non disponible sur cet appareil',
    uploadTitle:'Téléverser une radiographie', uploadHelp:'Glissez-déposez ou choisissez une image JPG, PNG ou WebP', predict:'Analyser', reset:'Réinitialiser', confidence:'Confiance',
    normal:'NORMAL', pneumonia:'PNEUMONIA', disclaimer:'AntiPneumo est un prototype expérimental à des fins éducatives et de recherche. Il ne remplace pas l’avis d’un professionnel de santé et ne constitue pas un dispositif médical validé.',
    invalidFormat:'Format non supporté. Utilisez JPEG, PNG ou WebP.', tooLarge:'Le fichier dépasse la limite de 10 MB.', unreadable:'Image invalide ou illisible.', backendUnavailable:'Backend indisponible.', modelUnavailable:'Le modèle final n’est pas chargé.',
    testMetrics:'Métriques de test', validationMetrics:'Métriques de validation', noData:'Aucune donnée disponible', architecture:'Architecture du système', startNoApi:'Aucun bouton de lancement n’est affiché : aucune API Backend ne déclenche l’entraînement.',
    scientificBenchmark:'Évaluation scientifique', accuracy:'Accuracy', precisionPneumonia:'Précision (PNEUMONIA)', recallPneumonia:'Rappel (PNEUMONIA)', f1Pneumonia:'F1-score (PNEUMONIA)', macroF1:'F1 macro', normalRecall:'Rappel NORMAL', trainingTime:'Temps d’entraînement', confusionMatrix:'Matrice de confusion', actualNormal:'Réel NORMAL', actualPneumonia:'Réel PNEUMONIA', centralizedCurve:'Courbe d’apprentissage centralisée', trainingLoss:'Perte d’entraînement', localTraining:'Entraînement local', transmission:'Transmission Kafka', redistribution:'Redistribution', coordinator:'Coordinateur', latest:'Dernier',
  },
  en: {
    dashboard:'Dashboard', detection:'Detection', federated:'Federated Learning', monitoring:'Monitoring', experiments:'Experiments', about:'About', cnnArchitecture:'CNN architecture', clients:'Clients', datasets:'Datasets', runs:'Runs', models:'Models', management:'Manage',
    overview:'Overview', backend:'Backend', model:'Global model', classes:'Classes', imageSize:'Image size', simulatedClients:'Simulated clients', rounds:'Rounds',
    online:'Online', offline:'Offline', unknown:'Unknown', notVerified:'Not verified', modelLoaded:'Model loaded', modelMissing:'Model missing',
    apiMode:'Backend/API mode', localMode:'Local inference', localUnavailable:'Not available on this device',
    uploadTitle:'Upload a chest X-ray', uploadHelp:'Drag and drop or select a JPEG, PNG or WebP image', predict:'Predict', reset:'Reset', confidence:'Confidence',
    normal:'NORMAL', pneumonia:'PNEUMONIA', disclaimer:'AntiPneumo is an experimental research and educational prototype. It does not replace professional medical advice and is not a validated medical device.',
    invalidFormat:'Unsupported format. Use JPEG, PNG or WebP.', tooLarge:'The file exceeds the 10 MB limit.', unreadable:'Invalid or unreadable image.', backendUnavailable:'Backend unavailable.', modelUnavailable:'The final model is not loaded.',
    testMetrics:'Test metrics', validationMetrics:'Validation metrics', noData:'No data available', architecture:'System architecture', startNoApi:'No training launch button is shown because no Backend API can start training.',
    scientificBenchmark:'Scientific benchmark', accuracy:'Accuracy', precisionPneumonia:'Precision (PNEUMONIA)', recallPneumonia:'Recall (PNEUMONIA)', f1Pneumonia:'F1-score (PNEUMONIA)', macroF1:'Macro F1', normalRecall:'NORMAL recall', trainingTime:'Training time', confusionMatrix:'Confusion matrix', actualNormal:'Actual NORMAL', actualPneumonia:'Actual PNEUMONIA', centralizedCurve:'Centralized learning curve', trainingLoss:'Training loss', localTraining:'Local training', transmission:'Kafka transmission', redistribution:'Redistribution', coordinator:'Coordinator', latest:'Latest',
  },
} as const

const AppContext = createContext<ContextValue | null>(null)
export function AppProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(() => (localStorage.getItem('antipneumo-theme') as Theme) || 'light')
  const [language, setLanguageState] = useState<Language>(() => (localStorage.getItem('antipneumo-language') as Language) || 'fr')
  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem('antipneumo-theme', theme) }, [theme])
  useEffect(() => { document.documentElement.lang = language; localStorage.setItem('antipneumo-language', language) }, [language])
  const value = useMemo(() => ({ theme, language,
    setTheme: (v: Theme) => setThemeState(v), setLanguage: (v: Language) => setLanguageState(v),
    t: (key: keyof typeof translations.fr) => translations[language][key] as string,
  }), [theme, language])
  return <AppContext.Provider value={value}>{children}</AppContext.Provider>
}
export function useApp() { const value = useContext(AppContext); if (!value) throw new Error('useApp requires AppProvider'); return value }
