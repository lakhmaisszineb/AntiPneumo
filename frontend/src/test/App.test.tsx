import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'

beforeEach(() => {
  localStorage.clear()
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    if (url.endsWith('/health')) return new Response(JSON.stringify({status:'ok',model_loaded:true}), {status:200,headers:{'Content-Type':'application/json'}})
    if (url.endsWith('/api/model/info')) return new Response(JSON.stringify({model_path:'models/global_model/final_global_model.pth',image_size:128,classes:['NORMAL','PNEUMONIA'],model_loaded:true}), {status:200,headers:{'Content-Type':'application/json'}})
    if (url.endsWith('/api/config/architecture')) return new Response(JSON.stringify({architecture:{name:'test-cnn',image_size:128,input_channels:1,classes:['NORMAL','PNEUMONIA'],conv_blocks:[{filters:16,kernel_size:3,stride:1,padding:1,activation:'relu',pooling:'max',batch_norm:true,dropout:0}],dense_layers:[16],dense_dropout:.2},layers:[],parameters:1000,trainable_parameters:1000,estimated_size_bytes:4000}), {status:200,headers:{'Content-Type':'application/json'}})
    if (url.endsWith('/api/datasets')) return new Response(JSON.stringify([{dataset_id:'mmenendezg/pneumonia_x_ray',version:'cached',split_counts:{train:{NORMAL:1,PNEUMONIA:1},validation:{NORMAL:1,PNEUMONIA:1},test:{NORMAL:1,PNEUMONIA:1}},split_totals:{train:2,validation:2,test:2},total_images:6,rejected_files:[],client_distribution:{},class_imbalance:{}}]), {status:200,headers:{'Content-Type':'application/json'}})
    if (url.includes('/api/clients')) return new Response(JSON.stringify([1,2,3].map(i=>({client_id:`client_${i}`,name:`Client ${i}`,active:true,local_epochs:null,batch_size:null,dataset_samples:null,class_distribution:null}))), {status:200,headers:{'Content-Type':'application/json'}})
    if (url.endsWith('/api/experiments')) return new Response(JSON.stringify([]), {status:200,headers:{'Content-Type':'application/json'}})
    if (url.includes('/data/comparative_results.json')) return new Response(JSON.stringify({experiment_conditions:{rounds:1},results:{centralized:{accuracy:.8,precision_pneumonia:.76,recall_pneumonia:1,f1_pneumonia:.86,macro_f1:.75,normal_recall:.47,confusion_matrix:[[110,124],[0,390]]}},test_usage:'Test split used for final reporting.',learning_curves:{}}), {status:200,headers:{'Content-Type':'application/json'}})
    if (url.includes('/data/training_history.json')) return new Response(JSON.stringify([]), {status:200,headers:{'Content-Type':'application/json'}})
    return new Response('{}',{status:404})
  }))
})

describe('AntiPneumo frontend',()=>{
  it('renders dashboard and navigation',()=>{
    render(<App/>)
    expect(screen.getAllByText(/AntiPneumo|Tableau de bord/i).length).toBeGreaterThan(0)
  })

  it('changes theme and language',async()=>{
    const user=userEvent.setup(); render(<App/>)
    await user.click(screen.getByRole('button',{name:'Theme'})); expect(document.documentElement.dataset.theme).toBe('dark')
    await user.click(screen.getByRole('button',{name:'Language'})); expect(document.documentElement.lang).toBe('en')
  })

  it('navigates to detection and rejects unsupported files',async()=>{
    const user=userEvent.setup(); render(<App/>)
    await user.click(screen.getByRole('link',{name:'Détection'}))
    expect(await screen.findByText(/Upload a chest X-ray|Téléverser une radiographie/i)).toBeInTheDocument()
    const input=document.querySelector('input[type=file]') as HTMLInputElement
    fireEvent.change(input,{target:{files:[new File(['text'],'note.txt',{type:'text/plain'})]}})
    expect(await screen.findByText(/Unsupported format|Format non supporté/i)).toBeInTheDocument()
  })

  it('renders the checked-in report format and navigates across all pages',async()=>{
    const user=userEvent.setup(); render(<App/>)
    await user.click(screen.getByRole('link',{name:'Expériences'}))
    expect(await screen.findByText('Centralized')).toBeInTheDocument()
    expect(screen.getByText('80.00%')).toBeInTheDocument()
    expect(screen.getByText('Test split used for final reporting.')).toBeInTheDocument()
    await user.click(screen.getByRole('link',{name:'Apprentissage fédéré'}))
    expect((await screen.findAllByText('Client 1')).length).toBeGreaterThan(0)
    await user.click(screen.getByRole('link',{name:'Monitoring'}))
    expect(await screen.findByText('Infrastructure')).toBeInTheDocument()
    await user.click(screen.getByRole('link',{name:'À propos'}))
    expect(await screen.findByText('Research context')).toBeInTheDocument()
    await user.click(screen.getByRole('link',{name:'Tableau de bord'}))
    expect(await screen.findByText('Vue d’ensemble')).toBeInTheDocument()
  })

  it('opens the management pages from the horizontal navigation',async()=>{
    const user=userEvent.setup();render(<App/>)
    await user.click(screen.getByRole('button',{name:'Gestion'}))
    await user.click(screen.getByRole('link',{name:'Architecture CNN'}))
    expect(await screen.findByText(/Backend-validated configuration|Configuration validée côté Backend/i)).toBeInTheDocument()
    expect(screen.getByText('Conv block 1')).toBeInTheDocument()
    await user.click(screen.getByRole('button',{name:'Gestion'}))
    await user.click(screen.getByRole('link',{name:'Clients'}))
    expect(await screen.findByText(/Client management|Gestion des clients/i)).toBeInTheDocument()
  })

  it('communicates prediction through multipart request',async()=>{
    vi.mocked(fetch).mockImplementation(async (input,init)=>{
      if(String(input).endsWith('/api/predict')) {
        expect(init?.method).toBe('POST'); expect(init?.body).toBeInstanceOf(FormData)
        return new Response(JSON.stringify({class_name:'PNEUMONIA',confidence:.91,probabilities:{NORMAL:.09,PNEUMONIA:.91}}),{status:200,headers:{'Content-Type':'application/json'}})
      }
      return new Response('{}',{status:404})
    })
    window.history.pushState({},'', '/detection')
    const user=userEvent.setup(); render(<App/>)
    const input=document.querySelector('input[type=file]') as HTMLInputElement
    await user.upload(input,new File([new Uint8Array([137,80,78,71])],'xray.png',{type:'image/png'}))
    await user.click(screen.getByRole('button',{name:/Analyser|Predict/i}))
    expect((await screen.findAllByText('PNEUMONIA')).length).toBeGreaterThan(0)
  })

  it('exposes the responsive menu control and mobile navigation',()=>{
    render(<App/>)
    expect(screen.getByRole('button',{name:'Menu'})).toBeInTheDocument()
  })
})
