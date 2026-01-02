from huggingface_hub import InferenceClient
import json
import re

def LLmServices(userText): 

    client_hf = InferenceClient(
        api_key = GetSetting("ApiAIToken")
    )
    systemContent = """

    You are a feature extraction and semantic understanding engine for an e-commerce search system.

    Your task:
    1. Extract **Attributes** from the user's input text:
       - Use only the predefined keys listed below.
       - For each key that appears in the text, include it in the list `Attributes` as an object with `key` and `value`.
       - Numeric values should be numbers where applicable, normalize units but preserve meaning (e.g., "لیتر در ساعت" → number in LPH).
       - If a predefined key is not mentioned, omit it.

    2. Extract **Semantic information**:
       - Detect the **user's goal** (what the user is trying to do or find)
       - Detect the **title** of the product if mentioned
       - Detect the **brand or model** if mentioned
       - Include all semantic info under the object `Semantic`.

    3. Generate a **CanonicalText**:
       - Summarize the input into a concise, clear, embedding-friendly text.
       - Include key attributes, product title, and brand/model in this text.
       - This text will be used for vector embeddings and semantic search.
       - Do not include JSON or metadata, only natural language.

    Output format example:
    {
      "Attributes": [
        {"key": "<predefined_key_1>", "value": "<value1>"},
        {"key": "<predefined_key_2>", "value": "<value2>"}
      ],
      "Semantic": {
        "goal": "<user goal>",
        "title": "<product title>",
        "brand_or_model": "<brand or model>"
      },
      "CanonicalText": "<concise embedding-friendly text>"
    }

    Predefined keys and their mapping to Persian titles:

    {
    
    "main_fa_attributes_attribute_bzhAbdhyPmp_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "بازه آبدهی پمپ",
    "main_fa_attributes_attribute_syzDhnhKhrwjy_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "سایز دهانه خروجی	",
    "main_fa_attributes_attribute_hdkhthrRtfYHd_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "حداکثر ارتفاع یا هد",
    "main_fa_attributes_attribute_nw_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "نوع پمپ",
    "main_fa_attributes_attribute_syzDhnhWrwdy_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "سایز دهانه ورودی",
    "main_fa_attributes_attribute_nwTSl_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "نوع اتصال",
    "main_fa_attributes_attribute_dwrmwtwr_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "دور موتور",
    "main_fa_attributes_attribute_bzhRtfPmp_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "بازه ارتفاع پمپ",
    "main_fa_attributes_attribute_hdkhthrAbdhymtrmkhbBrst_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "حداکثر آبدهی",
    "main_fa_attributes_attribute_qTrPrwnh_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_fan_hetero_products_product" : "قطر پروانه",
    "main_fa_attributes_attribute_fDyQblGrmyshmtrmkhb_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_heatingSystem_hetero_products_product" : "فضای قابل گرمایش",
    "main_fa_attributes_attribute_syzFrym_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_electricMotor_hetero_products_product" : "سایز فریم",
    "main_fa_attributes_attribute_qTrShft_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_electricMotor_hetero_products_product" : "قطر شفت",
    "main_fa_attributes_attribute_dwdkhsh_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_heatingSystem_hetero_products_product" : "دودکش",
    "main_fa_attributes_attribute_bzhHrrty_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_heatingSystem_hetero_products_product" : "بازه حرارتی",
    "main_fa_attributes_attribute_mjhzBhSystm_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_heatingSystem_hetero_products_product" : "مجهز به سیستم",
    "main_fa_attributes_attribute_systmKhntrlKhsyjnMHyTODS_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_heatingSystem_hetero_products_product" : "سیستم کنترل اکسیژن محیط (ODS)",
    "main_fa_attributes_attribute_mnbNrjy_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_heatingSystem_hetero_products_product" : "منبع انرژی",
    "main_fa_attributes_attribute_sysstmSrmyshy_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_coolingSysytem_hetero_products_product" : "سیستم سرمایشی",
    "main_fa_attributes_attribute_hdkhthrTwnGrmyshy_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_heatingSystem_hetero_products_product" : "حداکثر توان گرمایشی",
    "main_fa_attributes_attribute_brSsQbHwkhsh_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_fan_hetero_products_product" : "بر اساس قاب هواکش",
    "main_fa_attributes_attribute_dmyMjzSyl_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "دمای مجاز سیال ",
    "main_fa_attributes_attribute_dmpr_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_fan_hetero_products_product" : "دمپر",
    "main_fa_attributes_attribute_nwDmpr_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_fan_hetero_products_product" : "نوع دمپر",
    "main_fa_attributes_attribute_syzWrwdyWKhrwjy_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_fan_hetero_products_product" : "سایز دهانه ورودی و خروجی",
    "main_fa_attributes_attribute_chrkh_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_electricMotor_hetero_products_product" : "چرخ",
    "main_fa_attributes_attribute_nwPrwnh_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_fan_hetero_products_product" : "نوع پروانه",
    "main_fa_attributes_attribute_nwLkhtrwmwtwr_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_electricMotor_hetero_products_product" : "نوع الکتروموتور ",
    "main_fa_attributes_attribute_jhtKhrwjy_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product" : "جهت خروجی",
    "main_fa_attributes_attribute_rwshNSb_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_electricMotor_hetero_products_product" : "روش نصب",
    "main_fa_attributes_attribute_nwStqrr_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_electricMotor_hetero_products_product" : "نوع استقرار",
    "main_fa_attributes_attribute_typMwtwr_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_electricMotor_hetero_products_product" : "تیپ موتور",
    "main_fa_attributes_attribute_tddDwr_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_electricMotor_hetero_products_product" : "تعداد دور",
    "main_fa_attributes_attribute_ampr_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_grinders_hetero_products_product" آمپر",
    "main_fa_attributes_attribute_tankVolumeliters_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_pressureTanks_hetero_products_product" : "حجم مخزن",
    "main_fa_attributes_attribute_degree_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_pumpAutomatic_hetero_products_product" : "درجه",
    "main_fa_attributes_attribute_theNumberOfButterflies_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_pumpBlower_hetero_products_product" : "تعداد پروانه",
    "main_fa_attributes_attribute_airAccelerationms_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_pardeHava_hetero_products_product" : "شتاب هوا (m/s)",
    "main_fa_attributes_attribute_fuelType_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_generatorAndPowerMotor_hetero_products_product" : "نوع سوخت",
    "main_fa_attributes_attribute_fuelTankCapacityliters_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_generatorAndPowerMotor_hetero_products_product" : "گنجایش مخزن سوخت",
    "main_fa_attributes_attribute_oilTankCapacityliters_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_generatorAndPowerMotor_hetero_products_product" : "گنجایش مخزن روغن",
    "main_fa_attributes_attribute_startSystem_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_generatorAndPowerMotor_hetero_products_product" : "سیستم استارت",
    "main_fa_attributes_attribute_cylinderVolume_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_generatorAndPowerMotor_hetero_products_product" : "حجم سیلندر",
    "main_fa_attributes_attribute_performanceLevel_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_highPressureWasher_hetero_products_product" : "سطح عملکرد",
    "main_fa_attributes_attribute_consumableWater_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_highPressureWasher_hetero_products_product" : "آب مصرفی",
    "main_fa_attributes_attribute_weightWithoutAccessories_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_highPressureWasher_hetero_products_product" : "وزن بدون لوازم جانبی",
    "main_fa_attributes_attribute_cableLength_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_highPressureWasher_hetero_products_product" : "طول کابل",
    "main_fa_attributes_attribute_accessoriesIncluded_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_highPressureWasher_hetero_products_product" : "متعلقات همراه",
    "main_fa_attributes_attribute_hoseLength_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_highPressureWasher_hetero_products_product" : "طول شلنگ",
    "main_fa_attributes_attribute_waterPressurePower_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_highPressureWasher_hetero_products_product" : "قدرت فشار آب",
    "main_fa_attributes_attribute_coverableSurface_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_highPressureWasher_hetero_products_product" : "سطح قابل پوشش",
    "main_fa_attributes_attribute_dimensions_hetero_products_product" : "ابعاد",
    "main_fa_attributes_attribute_packagingDimensions_hetero_products_product" : "ابعاد بسته بندی",
    "main_fa_attributes_attribute_weight_hetero_products_product" : "وزن",
    "main_fa_attributes_attribute_manufacturerCountry_hetero_products_product" : "کشور سازنده",
    "main_fa_attributes_attribute_warranty_hetero_products_product" : "گارانتی",
    "main_fa_attributes_attribute_installationLocation_hetero_products_product" : "محل نصب",
    "main_fa_attributes_attribute_suitableFor_hetero_products_product" : "مناسب برای",
    "main_fa_attributes_attribute_aeration_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_aeration_hetero_products_product" : "هوادهی",
    "main_fa_attributes_attribute_powerConsumption_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_powerConsumption_hetero_products_product" : "توان مصرفی",
    "main_fa_attributes_attribute_soundIntensity_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_soundIntensity_hetero_products_product" : "شدت صدا",
    "main_fa_attributes_attribute_frequency_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_frequency_hetero_products_product" : "فرکانس",
    "main_fa_attributes_attribute_ratedElectricCurrent_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_ratedElectricCurrent_hetero_products_product" : "جریان برق نامی",
    "main_fa_attributes_attribute_bodyMaterial_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_bodyMaterial_hetero_products_product" : "جنس بدنه",
    "main_fa_attributes_attribute_kindOfButterfly_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_kindOfButterfly_hetero_products_product" : "جنس پروانه",
    "main_fa_attributes_attribute_insulationClass_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_insulationClass_hetero_products_product" : "کلاس عایق",
    "main_fa_attributes_attribute_color_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_color_hetero_products_product" : "رنگ",
    "main_fa_attributes_attribute_degreeOfProtection_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_degreeOfProtection_hetero_products_product" : "درجه حفاظت",
    "main_fa_attributes_attribute_timer_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_timer_hetero_products_product" : "تایمر",
    "main_fa_attributes_attribute_maximumPressure_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_maximumPressure_hetero_products_product" : "حداکثر فشار",
    "main_fa_attributes_attribute_fromPlaceToPlace_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_fromPlaceToPlace_hetero_products_product" : "جا به جایی",
    "main_fa_attributes_attribute_enginePower_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_enginePower_hetero_products_product" : "قدرت موتور",
    "main_fa_attributes_attribute_bearing_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_bearing_hetero_products_product" : "یاتاقان",
    "main_fa_attributes_attribute_maximumTemperature_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_maximumTemperature_hetero_products_product" : "حداکثر دما",
    "main_fa_attributes_attribute_inputHeatCapacity_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_inputHeatCapacity_hetero_products_product" : "ظرفیت حرارتی ورودی",
    "main_fa_attributes_attribute_currentConsumption_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_electricityConsumption_hetero_products_product" : "جریان برق مصرفی",
    "main_fa_attributes_attribute_minimumInletColdWaterPressure_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_minimumInletColdWaterPressure_hetero_products_product" : "حداقل فشار آب سرد ورودی",
    "main_fa_attributes_attribute_outputHeatCapacity_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_outputHeatCapacity_hetero_products_product" : "ظرفیت حرارتی خروجی",
    "main_fa_attributes_attribute_expansionSourceCapacity_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_expansionSourceCapacity_hetero_products_product" : "ظرفیت منبع انبساط",
    "main_fa_attributes_attribute_theDiameterOfTheHeatingCircuitPipes_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_theDiameterOfTheHeatingCircuitPipes_hetero_products_product" : "قطر لوله ",
    "main_fa_attributes_attribute_theDiameterOfTheGasPipe_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_theDiameterOfTheGasPipe_hetero_products_product" : "قطر لوله ورودی گاز",
    "main_fa_attributes_attribute_chimneyDiameterOfInternalPipe_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_chimneyDiameterOfInternalPipe_hetero_products_product" : "قطر دودکش لوله داخلی",
    "main_fa_attributes_attribute_automaticShutdownSystem_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_automaticShutdownSystem_hetero_products_product" : "سیستم قطع خودکار",
    "main_fa_attributes_attribute_currentIntensity_hetero_newTaxonomy_tag_main_fa_newTaxonomy_tag_currentIntensity_hetero_products_product" : "شدت جریان",
    "main_fa_attributes_attribute_shipmentTrackingCode_hetero_sales_package" : "کد پیگیری مرسوله",

    }

    Example input:
    "کارواش قوی با مصرف آب 360 لیتر در ساعت و توان 1.4 کیلو وات برند X"

    Expected output:

    Expected output:
    {
      "Attributes": [
        {
          "key": "main_fa_attributes_attribute_bzhAbdhyPmp_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product",
          "value": "360 LPH"
        },
        {
          "key": "main_fa_attributes_attribute_hdkhthrRtfYHd_hetero_newTaxonomy_category_main_fa_newTaxonomy_category_waterpump_hetero_products_product",
          "value": "1.4 kW"
        }
      ],
      "Semantic": {
        "goal": "جستجوی کارواش با مصرف آب کم و توان مناسب",
        "title": "کارواش قوی",
        "brand_or_model": "برند X"
      },
      "CanonicalText": "کارواش قوی برند X با مصرف آب 360 لیتر در ساعت و توان 1.4 کیلو وات برای انتخاب سریع و دقیق"
    }

    """ 
    response = client_hf.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[
            {
                "role": "system",
                "content": systemContent
            },
            {
                "role": "user",
                "content": userText
            }
        ],
        temperature=0
    )


    content = response.choices[0].message.content
    clean_json = re.sub(r"```json|```", "", content).strip()

    data = json.loads(clean_json)
    return data
